//! Shared JSON/YAML/HTML/console report output for `guidellm run` and `guidellm export`.

mod console;
mod html;

use std::path::{Path, PathBuf};

use guidellm_config::BenchmarkScenario;
use guidellm_schemas::{BenchmarkRequests, GenerativeMetrics};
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
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub run_index: usize,
    #[serde(default)]
    pub strategy: serde_json::Value,
    #[serde(default)]
    pub metrics: GenerativeMetrics,
    /// Per-request samples under successful/errored/incomplete (Python schema).
    #[serde(default)]
    pub requests: BenchmarkRequests,
    /// Unix epoch seconds (wall clock), matching Python benchmark.start_time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_time: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_time: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_duration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown_duration: Option<f64>,
    #[serde(default)]
    pub scheduler_metrics: SchedulerMetrics,
}

/// Scheduler-level samples. `generation_delay` is one observation per conversation.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SchedulerMetrics {
    #[serde(default)]
    pub generation_delay: guidellm_schemas::PyDistribution,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_start_time: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measure_start_time: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measure_end_time: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_end_time: Option<f64>,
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

    pub fn save_file(
        &self,
        path: impl AsRef<Path>,
        type_hint: Option<&str>,
    ) -> Result<PathBuf, ReportError> {
        let file_path = resolve_path(path.as_ref());
        if let Some(parent) = file_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file_type = type_hint
            .map(|s| s.to_string())
            .or_else(|| {
                file_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_string())
            })
            .unwrap_or_else(|| "json".into());

        let text = match file_type.as_str() {
            "json" => {
                serde_json::to_string_pretty(self).map_err(|e| ReportError::Serde(e.to_string()))?
            }
            "yaml" | "yml" => {
                serde_yaml::to_string(self).map_err(|e| ReportError::Serde(e.to_string()))?
            }
            other => return Err(ReportError::UnsupportedType(other.into())),
        };
        std::fs::write(&file_path, text)?;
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

fn resolve_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(GenerativeBenchmarksReport::DEFAULT_FILE)
    } else if path.as_os_str().is_empty() {
        PathBuf::from(GenerativeBenchmarksReport::DEFAULT_FILE)
    } else {
        path.to_path_buf()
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

    let mut written = Vec::new();
    let mut generated = Vec::new();
    let mut wrote_file = false;
    for out in outputs {
        match out {
            guidellm_config::OutputArgs::Console => {
                // Already printed above; keep for CLI parity with kind=console.
                generated.push(GeneratedOutput {
                    kind: "console".into(),
                    value: "printed to console".into(),
                });
            }
            guidellm_config::OutputArgs::Json { path } => {
                let saved = report.save_file(path, Some("json"))?;
                generated.push(GeneratedOutput {
                    kind: "json".into(),
                    value: saved.display().to_string(),
                });
                written.push(saved);
                wrote_file = true;
            }
            guidellm_config::OutputArgs::Yaml { path } => {
                let saved = report.save_file(path, Some("yaml"))?;
                generated.push(GeneratedOutput {
                    kind: "yaml".into(),
                    value: saved.display().to_string(),
                });
                written.push(saved);
                wrote_file = true;
            }
            guidellm_config::OutputArgs::Html { path } => {
                let value =
                    serde_json::to_value(report).map_err(|e| ReportError::Serde(e.to_string()))?;
                let saved = html::write_html_file(&value, Path::new(path))?;
                generated.push(GeneratedOutput {
                    kind: "html".into(),
                    value: saved.display().to_string(),
                });
                written.push(saved);
                wrote_file = true;
            }
        }
    }
    let only_console = !outputs.is_empty()
        && outputs
            .iter()
            .all(|o| matches!(o, guidellm_config::OutputArgs::Console));
    if !only_console && !wrote_file {
        let saved = report.save_file(GenerativeBenchmarksReport::DEFAULT_FILE, Some("json"))?;
        generated.push(GeneratedOutput {
            kind: "json".into(),
            value: saved.display().to_string(),
        });
        written.push(saved);
    }
    if print_console {
        let count = run_complete_banner.then_some(report.benchmarks.len());
        print_generated_outputs(count, &generated).map_err(ReportError::Io)?;
    }
    Ok(written)
}

/// Load a report for export: prefer Rust typed deserialize, else raw JSON
/// (Python GuideLLM schema) so console tables still work.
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
                let mut written = Vec::new();
                let mut generated = Vec::new();
                for out in outputs {
                    match out {
                        guidellm_config::OutputArgs::Console => {
                            generated.push(GeneratedOutput {
                                kind: "console".into(),
                                value: "printed to console".into(),
                            });
                        }
                        guidellm_config::OutputArgs::Json { path } => {
                            let file_path = resolve_path(Path::new(path));
                            if let Some(parent) = file_path.parent() {
                                std::fs::create_dir_all(parent)?;
                            }
                            let text = serde_json::to_string_pretty(value)
                                .map_err(|e| ReportError::Serde(e.to_string()))?;
                            std::fs::write(&file_path, text)?;
                            generated.push(GeneratedOutput {
                                kind: "json".into(),
                                value: file_path.display().to_string(),
                            });
                            written.push(file_path);
                        }
                        guidellm_config::OutputArgs::Yaml { path } => {
                            let file_path = resolve_path(Path::new(path));
                            if let Some(parent) = file_path.parent() {
                                std::fs::create_dir_all(parent)?;
                            }
                            let text = serde_yaml::to_string(value)
                                .map_err(|e| ReportError::Serde(e.to_string()))?;
                            std::fs::write(&file_path, text)?;
                            generated.push(GeneratedOutput {
                                kind: "yaml".into(),
                                value: file_path.display().to_string(),
                            });
                            written.push(file_path);
                        }
                        guidellm_config::OutputArgs::Html { path } => {
                            let saved = html::write_html_file(value, Path::new(path))?;
                            generated.push(GeneratedOutput {
                                kind: "html".into(),
                                value: saved.display().to_string(),
                            });
                            written.push(saved);
                        }
                    }
                }
                print_generated_outputs(None, &generated).map_err(ReportError::Io)?;
                Ok(written)
            }
        }
    }
}
