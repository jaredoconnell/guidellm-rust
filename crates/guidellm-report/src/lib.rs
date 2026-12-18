//! Shared JSON/YAML/HTML/console report output for `guidellm run` and `guidellm export`.

mod console;
mod html;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use guidellm_config::BenchmarkScenario;
use guidellm_schemas::{
    default_warning_rules, BenchmarkRequests, BenchmarkWarning, WarningOperator, WarningRuleArgs,
    WarningUnit,
};
use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use console::{
    print_console_from_json_value, print_console_from_json_value_to, print_console_report,
    print_console_report_to, print_generated_outputs, print_generated_outputs_to, GeneratedOutput,
};
pub use html::{build_report_view, render_html_report};

#[derive(Debug, Error)]
pub enum ReportError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialize error: {0}")]
    Serde(String),
    #[error("unsupported report type for {0}")]
    UnsupportedType(String),
    /// One or more outputs failed after the rest were attempted.
    #[error("Failed to write output(s): {kinds}")]
    Outputs { kinds: String, details: Vec<String> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerativeBenchmarkMetadata {
    #[serde(default = "report_version")]
    pub version: u32,
    #[serde(default)]
    pub guidellm_version: String,
    /// Kept for Python schema compatibility; Rust writes `"rust"`.
    #[serde(default)]
    pub python_version: String,
    #[serde(default)]
    pub platform: String,
}

fn report_version() -> u32 {
    2
}

impl Default for GenerativeBenchmarkMetadata {
    fn default() -> Self {
        Self {
            version: 2,
            guidellm_version: format!("{}+rust", env!("CARGO_PKG_VERSION")),
            python_version: "rust".into(),
            platform: std::env::consts::OS.to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerativeBenchmark {
    /// Python discriminator. Extra top-level fields are allowed on load.
    #[serde(rename = "type_", default = "generative_benchmark_type")]
    pub type_: String,
    pub config: BenchmarkConfig,
    #[serde(default)]
    pub scheduler_state: SchedulerState,
    #[serde(default)]
    pub scheduler_metrics: SchedulerMetrics,
    #[serde(default)]
    pub metrics: guidellm_schemas::PythonGenerativeMetrics,
    /// Per-request samples under successful/errored/incomplete (Python schema).
    #[serde(default)]
    pub requests: BenchmarkRequests,
    /// Unix epoch seconds (wall clock), matching Python benchmark.start_time.
    #[serde(default)]
    pub start_time: f64,
    #[serde(default)]
    pub end_time: f64,
    #[serde(default)]
    pub duration: f64,
    #[serde(default)]
    pub warmup_duration: f64,
    #[serde(default)]
    pub cooldown_duration: f64,
    /// Post-run warnings. Always present to match Python's report.
    #[serde(default, deserialize_with = "deserialize_warnings")]
    pub warnings: Vec<BenchmarkWarning>,
}

fn generative_benchmark_type() -> String {
    "generative_benchmark".into()
}

/// Load structured warnings, upgrading legacy string entries from old Rust files.
fn deserialize_warnings<'de, D>(deserializer: D) -> Result<Vec<BenchmarkWarning>, D::Error>
where
    D: Deserializer<'de>,
{
    let entries = Option::<Vec<serde_json::Value>>::deserialize(deserializer)?;
    let Some(entries) = entries else {
        return Ok(Vec::new());
    };
    entries
        .into_iter()
        .map(|entry| match entry {
            serde_json::Value::String(message) => Ok(BenchmarkWarning {
                code: "legacy".into(),
                message,
                observed: 0.0,
                operator: WarningOperator::Gt,
                target: 0.0,
                unit: WarningUnit::Seconds,
                sample_count: 0,
                note: String::new(),
            }),
            other => serde_json::from_value(other).map_err(de::Error::custom),
        })
        .collect()
}

/// Per-benchmark execution snapshot. `strategy.type_` is the scheduler discriminator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkConfig {
    #[serde(rename = "id_")]
    pub id_: String,
    pub run_id: String,
    pub run_index: usize,
    pub strategy: serde_json::Value,
    #[serde(default)]
    pub constraints: serde_json::Value,
    #[serde(default)]
    pub sample_size: Option<usize>,
    #[serde(default)]
    pub warmup: guidellm_schemas::TransientPhaseConfig,
    #[serde(default)]
    pub cooldown: guidellm_schemas::TransientPhaseConfig,
    #[serde(default = "default_true")]
    pub prefer_response_metrics: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slo: Option<guidellm_schemas::GoodputSlo>,
    #[serde(default = "default_confidence")]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub profile: serde_json::Value,
    #[serde(default)]
    pub requests: serde_json::Value,
    #[serde(default)]
    pub backend: serde_json::Value,
    #[serde(default)]
    pub environment: serde_json::Value,
    /// Post-benchmark warning rules in effect for this run.
    #[serde(default = "default_warning_rules")]
    pub warnings: Vec<WarningRuleArgs>,
}

fn default_true() -> bool {
    true
}
fn default_confidence() -> Option<f64> {
    Some(0.95)
}

/// Scheduler counters. Fields Python defaults are filled when a file omits them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerState {
    #[serde(default = "default_neg")]
    pub node_id: i64,
    #[serde(default = "default_neg")]
    pub num_processes: i64,
    #[serde(default)]
    pub start_time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_time: Option<f64>,
    #[serde(default)]
    pub created_requests: u64,
    #[serde(default)]
    pub successful_requests: u64,
    #[serde(default)]
    pub errored_requests: u64,
    #[serde(default)]
    pub cancelled_requests: u64,
    #[serde(default)]
    pub processed_requests: u64,
}

fn default_neg() -> i64 {
    -1
}

impl Default for SchedulerState {
    fn default() -> Self {
        Self {
            node_id: -1,
            num_processes: -1,
            start_time: 0.0,
            end_time: None,
            created_requests: 0,
            successful_requests: 0,
            errored_requests: 0,
            cancelled_requests: 0,
            processed_requests: 0,
        }
    }
}

/// Scheduler timing block. Untracked queue averages use `-1.0` so the keys exist.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerMetrics {
    pub start_time: f64,
    /// Schedule window start (upstream `schedule_start_time`).
    #[serde(default)]
    pub schedule_start_time: f64,
    /// Schedule window end (upstream `schedule_end_time`).
    #[serde(default)]
    pub schedule_end_time: f64,
    pub request_start_time: f64,
    pub measure_start_time: f64,
    pub measure_end_time: f64,
    pub request_end_time: f64,
    pub end_time: f64,
    pub requests_made: guidellm_schemas::TurnTotals,
    pub generation_delay: guidellm_schemas::PyDistribution,
    /// How late the benchmark runtime's timer woke, in seconds.
    #[serde(default = "empty_distribution")]
    pub runtime_scheduling_lag: guidellm_schemas::PyDistribution,
    /// Upstream name for the same measurement (`worker_loop_lag`).
    #[serde(default = "empty_distribution")]
    pub worker_loop_lag: guidellm_schemas::PyDistribution,
    /// Per-worker busy fraction sampled during the run.
    #[serde(default = "empty_distribution")]
    pub runtime_worker_busy_ratio: guidellm_schemas::PyDistribution,
    /// Global runtime queue depth sampled during the run.
    #[serde(default = "empty_distribution")]
    pub runtime_global_queue_depth: guidellm_schemas::PyDistribution,
    #[serde(default = "default_neg_f")]
    pub queued_time_avg: f64,
    #[serde(default = "default_neg_f")]
    pub resolve_start_delay_avg: f64,
    #[serde(default = "default_neg_f")]
    pub resolve_targeted_start_delay_avg: f64,
    #[serde(default = "default_neg_f")]
    pub request_start_delay_avg: f64,
    #[serde(default = "default_neg_f")]
    pub request_targeted_start_delay_avg: f64,
    #[serde(default = "default_neg_f")]
    pub request_time_avg: f64,
    #[serde(default = "default_neg_f")]
    pub resolve_end_delay_avg: f64,
    #[serde(default = "default_neg_f")]
    pub resolve_time_avg: f64,
    #[serde(default = "default_neg_f")]
    pub finalized_delay_avg: f64,
    #[serde(default = "default_neg_f")]
    pub processed_delay_avg: f64,
    /// True when queuing stopped before the data iterator was exhausted.
    #[serde(default)]
    pub dataset_incomplete: bool,
    /// Strategy type identifier, such as `trace` or `concurrent`.
    #[serde(default)]
    pub strategy_type: String,
}

fn empty_distribution() -> guidellm_schemas::PyDistribution {
    guidellm_schemas::PyDistribution::from_samples(&[], None)
}

fn default_neg_f() -> f64 {
    -1.0
}

impl Default for SchedulerMetrics {
    fn default() -> Self {
        Self {
            start_time: 0.0,
            schedule_start_time: 0.0,
            schedule_end_time: 0.0,
            request_start_time: 0.0,
            measure_start_time: 0.0,
            measure_end_time: 0.0,
            request_end_time: 0.0,
            end_time: 0.0,
            requests_made: guidellm_schemas::TurnTotals::default(),
            generation_delay: guidellm_schemas::PyDistribution::from_samples(&[], None),
            runtime_scheduling_lag: empty_distribution(),
            worker_loop_lag: empty_distribution(),
            runtime_worker_busy_ratio: empty_distribution(),
            runtime_global_queue_depth: empty_distribution(),
            queued_time_avg: -1.0,
            resolve_start_delay_avg: -1.0,
            resolve_targeted_start_delay_avg: -1.0,
            request_start_delay_avg: -1.0,
            request_targeted_start_delay_avg: -1.0,
            request_time_avg: -1.0,
            resolve_end_delay_avg: -1.0,
            resolve_time_avg: -1.0,
            finalized_delay_avg: -1.0,
            processed_delay_avg: -1.0,
            dataset_incomplete: false,
            strategy_type: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerativeBenchmarksReport {
    #[serde(default)]
    pub metadata: GenerativeBenchmarkMetadata,
    pub config: BenchmarkScenario,
    #[serde(default)]
    pub benchmarks: Vec<GenerativeBenchmark>,
    /// Profile conclusions (goodput search, knee detection).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conclusions: Vec<serde_json::Value>,
}

impl GenerativeBenchmarksReport {
    pub const DEFAULT_FILE: &'static str = "benchmarks.json";

    pub fn new(config: BenchmarkScenario) -> Self {
        Self {
            metadata: GenerativeBenchmarkMetadata::default(),
            config,
            benchmarks: Vec::new(),
            conclusions: Vec::new(),
        }
    }

    pub fn save_file(&self, path: impl AsRef<Path>, type_: &str) -> Result<PathBuf, ReportError> {
        let file_path = resolve_save_path(path.as_ref(), type_);
        if let Some(parent) = file_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if let Some(warning) = output_suffix_warning(&file_path, type_) {
            eprintln!("Warning: {warning}");
        }
        write_report_file(self, &file_path, type_)?;
        Ok(file_path)
    }

    pub fn load_file(path: impl AsRef<Path>, type_hint: Option<&str>) -> Result<Self, ReportError> {
        let file_path = resolve_path(path.as_ref());
        let text = std::fs::read_to_string(&file_path)?;
        let file_type = type_hint
            .map(|s| s.to_string())
            .or_else(|| {
                file_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_string())
            })
            .unwrap_or_else(|| "json".into());

        match file_type.as_str() {
            "json" => serde_json::from_str(&text).map_err(|e| ReportError::Serde(e.to_string())),
            "yaml" | "yml" => {
                serde_yaml::from_str(&text).map_err(|e| ReportError::Serde(e.to_string()))
            }
            other => Err(ReportError::UnsupportedType(other.into())),
        }
    }
}

/// Resolve a user-provided output path to a concrete file path: a directory
/// gets the default filename appended, and an empty path falls back to it too.
fn resolve_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(GenerativeBenchmarksReport::DEFAULT_FILE)
    } else if path.as_os_str().is_empty() {
        PathBuf::from(GenerativeBenchmarksReport::DEFAULT_FILE)
    } else {
        path.to_path_buf()
    }
}

/// Resolve an output path for a concrete output kind. Directories and empty
/// paths get `benchmarks.<kind>` rather than a JSON name.
fn resolve_save_path(path: &Path, type_: &str) -> PathBuf {
    if path.is_dir() {
        path.join(format!("benchmarks.{type_}"))
    } else if path.as_os_str().is_empty() {
        PathBuf::from(format!("benchmarks.{type_}"))
    } else {
        path.to_path_buf()
    }
}

/// Warn when a recognized JSON/YAML suffix names a different format than the
/// one about to be written (upstream `save_file` behavior).
pub fn output_suffix_warning(path: &Path, type_: &str) -> Option<String> {
    let suffix = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase())?;
    if !matches!(suffix.as_str(), "json" | "yaml" | "yml") {
        return None;
    }
    if (suffix == "json") != (type_ == "json") {
        Some(format!("Writing {type_} to {}", path.display()))
    } else {
        None
    }
}

/// Write report using configured output args (console / json / yaml).
///
/// Console summary tables are **always** printed (matching Python's
/// `GenerativeBenchmarkerConsole.finalize`), independent of `--output`.
/// File outputs return their paths.
pub fn write_outputs(
    report: &GenerativeBenchmarksReport,
    outputs: &[guidellm_config::OutputArgs],
) -> Result<Vec<PathBuf>, ReportError> {
    write_outputs_inner(report, outputs, true, true)
}

/// File outputs only. Used when `--disable-console` skips the summary tables.
pub fn write_outputs_files_only(
    report: &GenerativeBenchmarksReport,
    outputs: &[guidellm_config::OutputArgs],
) -> Result<Vec<PathBuf>, ReportError> {
    write_outputs_inner(report, outputs, false, false)
}

/// Console tables plus per-output lines, without the run-complete banner.
/// Matches Python `reimport_benchmarks_report`.
pub fn write_outputs_for_export(
    report: &GenerativeBenchmarksReport,
    outputs: &[guidellm_config::OutputArgs],
) -> Result<Vec<PathBuf>, ReportError> {
    write_outputs_inner(report, outputs, true, false)
}

/// Shared implementation behind [`write_outputs`], [`write_outputs_files_only`],
/// and [`write_outputs_for_export`], which only differ in whether console
/// tables print and whether the "run complete" banner line is shown.
fn write_outputs_inner(
    report: &GenerativeBenchmarksReport,
    outputs: &[guidellm_config::OutputArgs],
    print_console: bool,
    run_complete_banner: bool,
) -> Result<Vec<PathBuf>, ReportError> {
    if print_console {
        // Python does not gate finalize() on console being in outputs.
        print_console_report(report).map_err(ReportError::Io)?;
    }

    // One lazy JSON view shared by HTML and CSV outputs.
    let mut json_cache: Option<serde_json::Value> = None;
    let mut dispatched =
        dispatch_outputs(outputs, |out| write_output(report, out, &mut json_cache));
    let only_console = !outputs.is_empty()
        && outputs
            .iter()
            .all(|o| matches!(o, guidellm_config::OutputArgs::Console));
    // Only fall back to the default JSON when no requested output failed.
    // After a failure the caller should see the error, not an unexpected file.
    if !only_console && !dispatched.wrote_file && dispatched.errors.is_empty() {
        match report.save_file(GenerativeBenchmarksReport::DEFAULT_FILE, "json") {
            Ok(saved) => dispatched.record("json", saved),
            Err(err) => dispatched.record_error("json", &err),
        }
    }
    if print_console {
        let count = run_complete_banner.then_some(report.benchmarks.len());
        print_generated_outputs(count, &dispatched.generated).map_err(ReportError::Io)?;
    }
    dispatched.finish()
}

/// Tracks per-output bookkeeping shared by typed and raw dispatch.
struct OutputDispatch {
    written: Vec<PathBuf>,
    generated: Vec<GeneratedOutput>,
    wrote_file: bool,
    errors: Vec<(String, String)>,
}

impl OutputDispatch {
    fn record(&mut self, kind: &str, path: PathBuf) {
        self.generated.push(GeneratedOutput {
            kind: kind.to_string(),
            value: path.display().to_string(),
        });
        self.written.push(path);
        self.wrote_file = true;
    }

    fn record_console(&mut self) {
        // Already printed; keep for CLI parity with kind=console.
        self.generated.push(GeneratedOutput {
            kind: "console".into(),
            value: "printed to console".into(),
        });
    }

    fn record_error(&mut self, kind: &str, err: &ReportError) {
        eprintln!("Output '{kind}' failed to finalize: {err}");
        self.errors.push((kind.to_string(), err.to_string()));
    }

    fn finish(self) -> Result<Vec<PathBuf>, ReportError> {
        if !self.errors.is_empty() {
            return Err(output_errors(self.errors));
        }
        Ok(self.written)
    }
}

/// Run every requested output through `write`, sharing file tracking and
/// error aggregation between typed and raw reports.
fn dispatch_outputs(
    outputs: &[guidellm_config::OutputArgs],
    mut write: impl FnMut(&guidellm_config::OutputArgs) -> Result<Option<PathBuf>, ReportError>,
) -> OutputDispatch {
    let mut dispatched = OutputDispatch {
        written: Vec::new(),
        generated: Vec::new(),
        wrote_file: false,
        errors: Vec::new(),
    };
    for out in outputs {
        let kind = output_kind(out);
        match write(out) {
            Ok(Some(saved)) => dispatched.record(kind, saved),
            Ok(None) => dispatched.record_console(),
            Err(err) => dispatched.record_error(kind, &err),
        }
    }
    dispatched
}

/// Lazily build (once) the JSON view of a typed report for HTML and CSV.
fn report_json<'a>(
    report: &GenerativeBenchmarksReport,
    cache: &'a mut Option<serde_json::Value>,
) -> Result<&'a serde_json::Value, ReportError> {
    if cache.is_none() {
        let value = serde_json::to_value(report).map_err(|e| ReportError::Serde(e.to_string()))?;
        *cache = Some(value);
    }
    cache
        .as_ref()
        .ok_or_else(|| ReportError::Serde("report JSON cache missing".into()))
}

/// Build the aggregate error raised after every output was attempted.
fn output_errors(errors: Vec<(String, String)>) -> ReportError {
    let kinds = errors
        .iter()
        .map(|(kind, _)| kind.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    ReportError::Outputs {
        kinds,
        details: errors
            .into_iter()
            .map(|(kind, detail)| format!("{kind}: {detail}"))
            .collect(),
    }
}

/// Output kind name used for status lines and aggregate errors.
fn output_kind(out: &guidellm_config::OutputArgs) -> &'static str {
    match out {
        guidellm_config::OutputArgs::Console => "console",
        guidellm_config::OutputArgs::Json { .. } => "json",
        guidellm_config::OutputArgs::Yaml { .. } => "yaml",
        guidellm_config::OutputArgs::Html { .. } => "html",
        guidellm_config::OutputArgs::Csv { .. } => "csv",
        guidellm_config::OutputArgs::Plot { .. } => "plot",
    }
}

/// Write one output, returning its path (or `None` for console).
fn write_output(
    report: &GenerativeBenchmarksReport,
    out: &guidellm_config::OutputArgs,
    json_cache: &mut Option<serde_json::Value>,
) -> Result<Option<PathBuf>, ReportError> {
    match out {
        guidellm_config::OutputArgs::Console => Ok(None),
        guidellm_config::OutputArgs::Json { path } => report.save_file(path, "json").map(Some),
        guidellm_config::OutputArgs::Yaml { path } => report.save_file(path, "yaml").map(Some),
        guidellm_config::OutputArgs::Html { path } => {
            let value = report_json(report, json_cache)?;
            html::write_html_file(value, Path::new(path)).map(Some)
        }
        guidellm_config::OutputArgs::Csv { path } => {
            let value = report_json(report, json_cache)?;
            write_csv_file(value, Path::new(path)).map(Some)
        }
        guidellm_config::OutputArgs::Plot { .. } => Err(ReportError::UnsupportedType(
            "plot output is not implemented".into(),
        )),
    }
}

/// Write one output from a raw JSON report (Python schema).
fn write_raw_output(
    value: &serde_json::Value,
    out: &guidellm_config::OutputArgs,
) -> Result<Option<PathBuf>, ReportError> {
    match out {
        guidellm_config::OutputArgs::Console => Ok(None),
        guidellm_config::OutputArgs::Json { path } => {
            let file_path = resolve_save_path(Path::new(path), "json");
            write_raw_report(value, &file_path, "json")?;
            Ok(Some(file_path))
        }
        guidellm_config::OutputArgs::Yaml { path } => {
            let file_path = resolve_save_path(Path::new(path), "yaml");
            write_raw_report(value, &file_path, "yaml")?;
            Ok(Some(file_path))
        }
        guidellm_config::OutputArgs::Html { path } => {
            html::write_html_file(value, Path::new(path)).map(Some)
        }
        guidellm_config::OutputArgs::Csv { path } => {
            write_csv_file(value, Path::new(path)).map(Some)
        }
        guidellm_config::OutputArgs::Plot { .. } => Err(ReportError::UnsupportedType(
            "plot output is not implemented".into(),
        )),
    }
}

/// Serialize `value` with a streaming writer into a memory buffer.
///
/// Buffering before touching the destination protects an existing file from a
/// serialization failure.
fn serialize_report<T: Serialize + ?Sized>(value: &T, type_: &str) -> Result<Vec<u8>, ReportError> {
    let mut buffer = Vec::new();
    match type_ {
        "json" => serde_json::to_writer_pretty(&mut buffer, value)
            .map_err(|e| ReportError::Serde(e.to_string()))?,
        "yaml" | "yml" => serde_yaml::to_writer(&mut buffer, value)
            .map_err(|e| ReportError::Serde(e.to_string()))?,
        other => return Err(ReportError::UnsupportedType(other.into())),
    }
    Ok(buffer)
}

/// Serialize then write in one step.
///
/// `std::fs::write` truncates in place, which preserves the file's permissions
/// and follows symlinks exactly as before.
fn write_report_file<T: Serialize + ?Sized>(
    value: &T,
    file_path: &Path,
    type_: &str,
) -> Result<(), ReportError> {
    let buffer = serialize_report(value, type_)?;
    std::fs::write(file_path, buffer)?;
    Ok(())
}

/// Create parents, warn on a suffix mismatch, and write a raw report.
fn write_raw_report(
    value: &serde_json::Value,
    file_path: &Path,
    type_: &str,
) -> Result<(), ReportError> {
    // Preserve the raw path's original order: serialize, then warn, then create
    // parents, then write.
    let buffer = serialize_report(value, type_)?;
    if let Some(warning) = output_suffix_warning(file_path, type_) {
        eprintln!("Warning: {warning}");
    }
    if let Some(parent) = file_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(file_path, buffer)?;
    Ok(())
}

/// CSV with the same column groups as Python `GenerativeBenchmarkerCSV`.
/// Write Python `GenerativeBenchmarkerCSV`.
///
/// Shape: three header rows (group, field, units) followed by one row per
/// benchmark. Headers are the union of every run's columns, so conditional
/// audio/SLO blocks do not shift later values; missing cells are blank.
fn write_csv_file(report: &serde_json::Value, path: &Path) -> Result<PathBuf, ReportError> {
    let file_path = resolve_save_path(path, "csv");
    if let Some(parent) = file_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let benches = report
        .get("benchmarks")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    // Collect each benchmark's columns first, then write the union of all
    // headers. Conditional blocks (audio/SLO) differ per run; freezing headers
    // from the first benchmark would shift later values into the wrong column.
    let mut header_keys: Vec<Vec<String>> = Vec::new();
    let mut seen_headers: HashSet<Vec<String>> = HashSet::new();
    let mut bench_cols: Vec<Vec<(Vec<String>, String)>> = Vec::new();
    for bench in &benches {
        let mut cols: Vec<(Vec<String>, String)> = Vec::new();
        let add = |cols: &mut Vec<(Vec<String>, String)>,
                   group: &str,
                   field: &str,
                   units: &str,
                   value: String| {
            cols.push((vec![group.into(), field.into(), units.into()], value));
        };
        let config = bench
            .get("config")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        add(
            &mut cols,
            "Run Info",
            "Run ID",
            "",
            json_string(config.get("run_id")),
        );
        add(
            &mut cols,
            "Run Info",
            "Run Index",
            "",
            json_string(config.get("run_index")),
        );
        add(
            &mut cols,
            "Benchmark",
            "Type",
            "",
            json_string(bench.get("type_")),
        );
        add(
            &mut cols,
            "Benchmark",
            "ID",
            "",
            json_string(config.get("id_")),
        );
        // Python CSV writes `str(strategy)` (e.g. `concurrent@8`), not just the type.
        let strategy_label = config
            .get("strategy")
            .map(strategy_label_from_strategy)
            .unwrap_or_else(|| "unknown".into());
        add(&mut cols, "Benchmark", "Strategy", "", strategy_label);
        let metrics = bench.get("metrics");
        for status in ["successful", "incomplete", "errored", "total"] {
            add(
                &mut cols,
                "Request Counts",
                status,
                "",
                json_string(metrics.and_then(|m| m.pointer(&format!("/request_totals/{status}")))),
            );
        }
        let sched = bench.get("scheduler_metrics");
        for (field, key) in [
            ("Start Time", "start_time"),
            ("Request Start Time", "request_start_time"),
            ("Measure Start Time", "measure_start_time"),
            ("Measure End Time", "measure_end_time"),
            ("Request End Time", "request_end_time"),
            ("End Time", "end_time"),
        ] {
            add(
                &mut cols,
                "Timings",
                field,
                "",
                json_string(sched.and_then(|s| s.get(key))),
            );
        }
        add(
            &mut cols,
            "Timings",
            "Duration",
            "Sec",
            json_string(bench.get("duration")),
        );
        add(
            &mut cols,
            "Timings",
            "Warmup",
            "Sec",
            json_string(bench.get("warmup_duration")),
        );
        add(
            &mut cols,
            "Timings",
            "Cooldown",
            "Sec",
            json_string(bench.get("cooldown_duration")),
        );
        for (group, key) in [
            ("Request Latency", "request_latency"),
            ("TTFT", "time_to_first_token_ms"),
            ("ITL", "inter_token_latency_ms"),
            ("TPOT", "time_per_output_token_ms"),
            ("Prompt Tokens", "prompt_token_count"),
            ("Output Tokens", "output_token_count"),
        ] {
            // Presence is decided by count, not by the value: a measured zero
            // keeps its statistics, while an unobserved status stays blank.
            let present = dist_count(metrics, key, "successful") > 0;
            for stat in ["mean", "median", "p50", "p95"] {
                let pointer = if stat.starts_with('p') {
                    format!("/{key}/successful/percentiles/{stat}")
                } else {
                    format!("/{key}/successful/{stat}")
                };
                add(
                    &mut cols,
                    group,
                    "Successful",
                    stat,
                    if present {
                        json_string(metrics.and_then(|m| m.pointer(&pointer)))
                    } else {
                        String::new()
                    },
                );
            }
        }
        for (group, key) in [
            ("Audio Tokens", "audio/tokens"),
            ("Audio Frames", "audio/samples"),
            ("Audio Seconds", "audio/seconds"),
            ("Audio Bytes", "audio/bytes"),
            ("Audio TTFP (ms)", "audio/ttfp_ms"),
            ("Audio RTF", "audio/rtf"),
            ("Audio Underrun (seconds)", "audio/underrun_seconds"),
            ("Audio Continuity OK rate (0-1)", "audio/continuity_ok_rate"),
        ] {
            let dist_key = format!("{key}/output");
            let present = dist_count(metrics, &dist_key, "successful") > 0;
            for stat in ["mean", "median", "p50", "p95"] {
                let label = match stat {
                    "mean" => "Mean",
                    "median" => "Median",
                    "p50" => "p50",
                    _ => "p95",
                };
                let pointer = if stat.starts_with('p') {
                    format!("/{dist_key}/successful/percentiles/{stat}")
                } else {
                    format!("/{dist_key}/successful/{stat}")
                };
                add(
                    &mut cols,
                    group,
                    "Successful Output",
                    label,
                    if present {
                        json_string(metrics.and_then(|m| m.pointer(&pointer)))
                    } else {
                        String::new()
                    },
                );
            }
        }
        let audio = metrics.and_then(|metrics| metrics.get("audio"));
        let generated_audio = audio
            .filter(|_| dist_count(metrics, "audio/seconds/output", "successful") > 0)
            .and_then(|audio| audio.pointer("/seconds/output/successful/total_sum"));
        let throughput = audio.and_then(|audio| audio.get("audio_throughput"));
        let aggregate_rtf = audio.and_then(|audio| audio.get("aggregate_rtf"));
        if generated_audio.is_some() || throughput.is_some() || aggregate_rtf.is_some() {
            add(
                &mut cols,
                "Audio Summary",
                "Generated Output Audio",
                "Sec",
                json_string(generated_audio),
            );
            add(
                &mut cols,
                "Audio Summary",
                "Measured Benchmark Duration",
                "Sec",
                json_string(bench.get("duration")),
            );
            if throughput.is_some() {
                add(
                    &mut cols,
                    "Audio Summary",
                    "Audio Throughput",
                    "audio sec / wall sec",
                    json_string(throughput),
                );
            }
            if aggregate_rtf.is_some() {
                add(
                    &mut cols,
                    "Audio Summary",
                    "Aggregate RTF",
                    "Ratio",
                    json_string(aggregate_rtf),
                );
            }
        }
        for (group, key) in [
            ("Requests Per Second", "requests_per_second"),
            ("Output Tokens Per Second", "output_tokens_per_second"),
            ("Tokens Per Second", "tokens_per_second"),
        ] {
            let present = dist_count(metrics, key, "total") > 0;
            add(
                &mut cols,
                group,
                "Total Mean",
                "",
                if present {
                    json_string(metrics.and_then(|m| m.pointer(&format!("/{key}/total/mean"))))
                } else {
                    String::new()
                },
            );
        }
        if let Some(slo) = config.get("slo").filter(|value| value.is_object()) {
            add(
                &mut cols,
                "Server Throughput",
                "Successful Goodput/Sec",
                "mean",
                json_string(metrics.and_then(|m| m.pointer("/request_goodput/successful/mean"))),
            );
            add(
                &mut cols,
                "Server Throughput",
                "SLO Attainment",
                "",
                json_string(metrics.and_then(|m| m.get("slo_attainment"))),
            );
            add(
                &mut cols,
                "Server Throughput",
                "Output Token Goodput/Sec",
                "mean",
                json_string(
                    metrics.and_then(|m| m.pointer("/output_token_goodput/successful/mean")),
                ),
            );
            let by_metric = metrics.and_then(|m| m.get("slo_attainment_by_metric"));
            for name in ["ttft_ms", "tpot_ms", "e2el_ms"] {
                let Some(threshold) = slo.get(name) else {
                    continue;
                };
                let summary = by_metric.and_then(|value| value.get(name));
                for (label, value) in [
                    ("Threshold", json_string(Some(threshold))),
                    (
                        "Conforming Requests",
                        json_string(summary.and_then(|value| value.get("conforming_requests"))),
                    ),
                    (
                        "Determined Requests",
                        json_string(summary.and_then(|value| value.get("determined_requests"))),
                    ),
                    (
                        "Attainment",
                        json_string(summary.and_then(|value| value.get("attainment"))),
                    ),
                ] {
                    add(&mut cols, "SLO Attainment", name, label, value);
                }
            }
        }
        add(
            &mut cols,
            "Warnings",
            "Warnings",
            "",
            csv_warnings(bench.get("warnings")),
        );
        for (key, _) in &cols {
            if seen_headers.insert(key.clone()) {
                header_keys.push(key.clone());
            }
        }
        bench_cols.push(cols);
    }
    let headers = header_keys;
    let mut rows: Vec<Vec<String>> = Vec::with_capacity(bench_cols.len());
    for cols in bench_cols {
        let values: HashMap<Vec<String>, String> = cols.into_iter().collect();
        rows.push(
            headers
                .iter()
                .map(|key| values.get(key).cloned().unwrap_or_default())
                .collect(),
        );
    }
    let mut text = String::new();
    let width = headers.iter().map(|h| h.len()).max().unwrap_or(0);
    for row_idx in 0..width {
        let line: Vec<&str> = headers
            .iter()
            .map(|col| col.get(row_idx).map(String::as_str).unwrap_or(""))
            .collect();
        text.push_str(&csv_line(&line));
        text.push('\n');
    }
    for row in &rows {
        let refs: Vec<&str> = row.iter().map(String::as_str).collect();
        text.push_str(&csv_line(&refs));
        text.push('\n');
    }
    std::fs::write(&file_path, text)?;
    Ok(file_path)
}

/// Observation count for `metrics.<key>.<status>`; zero when absent.
fn dist_count(metrics: Option<&serde_json::Value>, key: &str, status: &str) -> u64 {
    metrics
        .and_then(|metrics| metrics.pointer(&format!("/{key}/{status}/count")))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0)
}

fn json_string(value: Option<&serde_json::Value>) -> String {
    match value {
        None | Some(serde_json::Value::Null) => String::new(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

/// One CSV cell for a benchmark's warnings: a JSON list of records.
fn csv_warnings(value: Option<&serde_json::Value>) -> String {
    let entries = value
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let records: Vec<serde_json::Value> = entries
        .into_iter()
        .map(|entry| match entry {
            serde_json::Value::String(message) => serde_json::json!({
                "code": "legacy",
                "message": message,
                "observed": 0.0,
                "operator": "gt",
                "target": 0.0,
                "unit": "seconds",
                "sample_count": 0,
                "note": "",
            }),
            other => other,
        })
        .collect();
    serde_json::Value::Array(records).to_string()
}

/// Full strategy label (`concurrent@8`, `users@8`, `constant@2.00`) from a
/// strategy JSON object, matching Python `str(strategy)`. Shared by the
/// console tables and the CSV export.
pub(crate) fn strategy_label_from_strategy(strategy: &serde_json::Value) -> String {
    let kind = strategy
        .get("type_")
        .or_else(|| strategy.get("kind"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown");
    let rate = strategy.get("rate").and_then(serde_json::Value::as_f64);
    match kind {
        "synchronous" => "synchronous".into(),
        "throughput" => match strategy
            .get("max_concurrency")
            .and_then(serde_json::Value::as_u64)
        {
            Some(n) => format!("throughput@{n}"),
            None => "throughput@unlimited".into(),
        },
        "constant" => format!("constant@{:.2}", rate.unwrap_or(0.0)),
        "poisson" => format!("poisson@{:.2}", rate.unwrap_or(0.0)),
        "replay" | "trace" => format!(
            "trace@{:.2}",
            strategy
                .get("time_scale")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(1.0)
        ),
        _ => {
            let count = strategy
                .get("users")
                .or_else(|| strategy.get("streams"))
                .and_then(serde_json::Value::as_u64);
            match count {
                Some(n) => format!("{kind}@{n}"),
                None => kind.to_string(),
            }
        }
    }
}

fn csv_line(fields: &[&str]) -> String {
    fields
        .iter()
        .map(|field| {
            if field.contains([',', '"', '\n']) {
                format!("\"{}\"", field.replace('"', "\"\""))
            } else {
                (*field).to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Load a report for export: prefer Rust typed deserialize, else raw JSON
/// (Python GuideLLM schema) so console tables still work.
///
/// The typed path validates the Rust shape; the raw fallback keeps Python
/// reports usable even when fields this port does not model are present.
/// YAML is accepted by extension; anything else is treated as JSON.
pub fn load_report_for_export(path: impl AsRef<Path>) -> Result<ExportReport, ReportError> {
    let file_path = resolve_path(path.as_ref());
    let text = std::fs::read_to_string(&file_path)?;
    let ext = file_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("json");

    if ext == "yaml" || ext == "yml" {
        let report: GenerativeBenchmarksReport =
            serde_yaml::from_str(&text).map_err(|e| ReportError::Serde(e.to_string()))?;
        return Ok(ExportReport::Typed(report));
    }

    match serde_json::from_str::<GenerativeBenchmarksReport>(&text) {
        Ok(report) => Ok(ExportReport::Typed(report)),
        Err(_) => {
            let value: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| ReportError::Serde(e.to_string()))?;
            Ok(ExportReport::RawJson(value))
        }
    }
}

#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum ExportReport {
    Typed(GenerativeBenchmarksReport),
    RawJson(serde_json::Value),
}

impl ExportReport {
    pub fn write_outputs(
        &self,
        outputs: &[guidellm_config::OutputArgs],
    ) -> Result<Vec<PathBuf>, ReportError> {
        match self {
            Self::Typed(report) => write_outputs_for_export(report, outputs),
            Self::RawJson(value) => {
                // Always print console from Python (or unknown) JSON shape.
                print_console_from_json_value(value).map_err(ReportError::Io)?;
                let dispatched = dispatch_outputs(outputs, |out| write_raw_output(value, out));
                print_generated_outputs(None, &dispatched.generated).map_err(ReportError::Io)?;
                // Raw reports have no default-JSON fallback: a failed output
                // surfaces its error instead.
                dispatched.finish()
            }
        }
    }
}

#[cfg(test)]
mod csv_tests {
    use super::write_csv_file;
    use serde_json::json;
    use std::path::Path;

    /// The CSV Strategy column carries full labels (concurrent@N, users@N).
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn csv_strategy_column_uses_full_labels() {
        let report = json!({
            "benchmarks": [
                {
                    "type_": "generative_benchmark",
                    "config": {
                        "run_id": "r1",
                        "run_index": 0,
                        "id_": "b1",
                        "strategy": {"type_": "concurrent", "streams": 4, "rampup_duration": 0.0}
                    }
                },
                {
                    "type_": "generative_benchmark",
                    "config": {
                        "run_id": "r2",
                        "run_index": 1,
                        "id_": "b2",
                        "strategy": {
                            "type_": "users",
                            "users": 8,
                            "rampup_duration": 5.0,
                        }
                    }
                }
            ]
        });
        let dir = std::env::temp_dir().join("guidellm_report_csv_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("strategies.csv");
        write_csv_file(&report, Path::new(path.to_str().unwrap())).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            text.contains("concurrent@4"),
            "missing concurrent@4 in {text}"
        );
        assert!(text.contains("users@8"), "missing users@8 in {text}");
    }

    /// Distribution columns follow observation count, not value magnitude, and
    /// SLO columns are emitted when objectives are configured.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn csv_gates_on_count_and_adds_slo_columns() {
        let report = json!({
            "benchmarks": [{
                "type_": "generative_benchmark",
                "config": {
                    "run_id": "r1",
                    "run_index": 0,
                    "id_": "b1",
                    "strategy": {"type_": "concurrent", "streams": 1},
                    "slo": {"ttft_ms": 200.0}
                },
                "metrics": {
                    // Empty distribution: no observations, so no statistics.
                    "request_latency": {
                        "successful": {"mean": 0.0, "median": 0.0, "count": 0}
                    },
                    // Measured zero: count > 0 keeps the statistics.
                    "prompt_token_count": {
                        "successful": {"mean": 0.0, "median": 0.0, "count": 1}
                    },
                    "slo_attainment": 0.75,
                    "request_goodput": {"successful": {"mean": 1.5}},
                    "output_token_goodput": {"successful": {"mean": 3.0}},
                    "slo_attainment_by_metric": {
                        "ttft_ms": {
                            "conforming_requests": 3,
                            "determined_requests": 4,
                            "attainment": 0.75
                        }
                    }
                }
            }]
        });
        let dir = std::env::temp_dir().join("guidellm_report_csv_slo_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("metrics.csv");
        write_csv_file(&report, Path::new(path.to_str().unwrap())).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines.len() >= 4,
            "expected three header rows and data: {text}"
        );
        let header: Vec<(&str, &str, &str)> = (0..lines[0].split(',').count())
            .map(|index| {
                (
                    lines[0].split(',').nth(index).unwrap_or(""),
                    lines[1].split(',').nth(index).unwrap_or(""),
                    lines[2].split(',').nth(index).unwrap_or(""),
                )
            })
            .collect();
        let cell = |group: &str, field: &str, units: &str| -> String {
            let index = header
                .iter()
                .position(|entry| *entry == (group, field, units))
                .unwrap_or_else(|| panic!("missing column {group}/{field}/{units}"));
            lines[3].split(',').nth(index).unwrap_or("").to_string()
        };

        assert_eq!(cell("Request Latency", "Successful", "mean"), "");
        assert_eq!(cell("Prompt Tokens", "Successful", "mean"), "0.0");
        assert_eq!(cell("Server Throughput", "SLO Attainment", ""), "0.75");
        assert_eq!(
            cell("Server Throughput", "Output Token Goodput/Sec", "mean"),
            "3.0"
        );
        assert_eq!(cell("SLO Attainment", "ttft_ms", "Attainment"), "0.75");
    }

    /// Runs with different conditional blocks stay aligned under one header.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn csv_aligns_columns_across_runs() {
        let report = json!({
            "benchmarks": [
                {
                    "type_": "generative_benchmark",
                    "config": {
                        "run_id": "r1",
                        "run_index": 0,
                        "id_": "b1",
                        "strategy": {"type_": "synchronous"}
                    },
                    "metrics": {}
                },
                {
                    "type_": "generative_benchmark",
                    "config": {
                        "run_id": "r2",
                        "run_index": 1,
                        "id_": "b2",
                        "strategy": {"type_": "synchronous"},
                        "slo": {"ttft_ms": 200.0}
                    },
                    "metrics": {
                        "slo_attainment": 0.5,
                        "request_goodput": {"successful": {"mean": 1.0}},
                        "output_token_goodput": {"successful": {"mean": 2.0}},
                        "slo_attainment_by_metric": {
                            "ttft_ms": {
                                "conforming_requests": 1,
                                "determined_requests": 2,
                                "attainment": 0.5
                            }
                        }
                    }
                }
            ]
        });
        let dir = std::env::temp_dir().join("guidellm_report_csv_align_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("align.csv");
        write_csv_file(&report, Path::new(path.to_str().unwrap())).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines.len() >= 5,
            "expected three headers and two rows: {text}"
        );

        let index = (0..lines[0].split(',').count())
            .find(|index| {
                lines[0].split(',').nth(*index) == Some("Server Throughput")
                    && lines[1].split(',').nth(*index) == Some("SLO Attainment")
                    && lines[2].split(',').nth(*index) == Some("")
            })
            .expect("SLO Attainment column");

        assert_eq!(lines[3].split(',').nth(index).unwrap_or(""), "");
        assert_eq!(lines[4].split(',').nth(index).unwrap_or(""), "0.5");
    }

    /// The Warnings column is a JSON list, empty when no warning fired.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn csv_warnings_column_is_a_json_list() {
        let report = json!({
            "benchmarks": [
                {
                    "config": {
                        "run_id": "r1",
                        "run_index": 0,
                        "id_": "b1",
                        "strategy": {"type_": "concurrent", "streams": 1}
                    },
                    "warnings": [{
                        "code": "slow",
                        "message": "msg",
                        "observed": 1.0,
                        "operator": "gt",
                        "target": 0.5,
                        "unit": "seconds",
                        "sample_count": 1,
                        "note": ""
                    }]
                },
                {
                    "config": {
                        "run_id": "r2",
                        "run_index": 1,
                        "id_": "b2",
                        "strategy": {"type_": "concurrent", "streams": 1}
                    }
                }
            ]
        });
        let dir = std::env::temp_dir().join("guidellm_report_csv_warnings_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("warnings.csv");
        write_csv_file(&report, Path::new(path.to_str().unwrap())).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0].split(',').next_back(), Some("Warnings"), "{text}");
        assert_eq!(lines[1].split(',').next_back(), Some("Warnings"), "{text}");
        assert!(text.contains("\"\"code\"\":\"\"slow\"\""), "{text}");
        assert!(text.contains("\"\"operator\"\":\"\"gt\"\""), "{text}");
        assert!(text.contains("\"\"target\"\":0.5"), "{text}");
        assert!(!text.contains("threshold"), "{text}");
        assert_eq!(lines[4].split(',').next_back(), Some("[]"), "{text}");
    }
}
