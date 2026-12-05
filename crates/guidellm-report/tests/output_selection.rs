//! Output kind selection, suffix warnings, and aggregate failures.
//!
//! ## WRITTEN BY AI ##

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use guidellm_config::{BenchmarkScenario, OutputArgs};
use guidellm_report::{
    output_suffix_warning, write_outputs_files_only, GenerativeBenchmarksReport,
};
use serde_json::json;

static COUNTER: AtomicU32 = AtomicU32::new(0);

fn temp_dir() -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("guidellm-outputs-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn scenario() -> BenchmarkScenario {
    serde_json::from_value(json!({
        "metadata": {"labels": {}},
        "spec": {
            "backend": {"kind": "openai_http", "target": "http://localhost:8000"},
            "profile": {"kind": "synchronous"},
            "data": [{"kind": "synthetic_text", "prompt_tokens": 1, "output_tokens": 1}],
            "outputs": [{"kind": "json"}]
        },
        "benchmarks": [null]
    }))
    .expect("scenario")
}

/// Warnings fire only when a recognized suffix names the other format.
///
/// ## WRITTEN BY AI ##
#[test]
fn suffix_mismatch_warns() {
    assert_eq!(
        output_suffix_warning(std::path::Path::new("x.json"), "yaml"),
        Some("Writing yaml to x.json".to_string())
    );
    assert_eq!(
        output_suffix_warning(std::path::Path::new("x.yaml"), "yaml"),
        None
    );
    assert_eq!(
        output_suffix_warning(std::path::Path::new("x.json"), "json"),
        None
    );
    assert_eq!(
        output_suffix_warning(std::path::Path::new("x.txt"), "json"),
        None
    );
    assert_eq!(
        output_suffix_warning(std::path::Path::new("x"), "json"),
        None
    );
}

/// The output `kind`, not the path suffix, chooses the serialization.
///
/// ## WRITTEN BY AI ##
#[test]
fn kind_is_authoritative() {
    let dir = temp_dir();
    let report = GenerativeBenchmarksReport::new(scenario());
    let path = dir.join("report.json");
    report.save_file(&path, "yaml").expect("save as yaml");
    let text = std::fs::read_to_string(&path).expect("read");
    let parsed: serde_json::Value = serde_yaml::from_str(&text).expect("yaml");
    assert!(parsed.get("config").is_some());
}

/// Every output is attempted; failures are aggregated after the rest succeed.
///
/// ## WRITTEN BY AI ##
#[test]
fn aggregate_failure_still_writes_others() {
    let dir = temp_dir();
    let blocker = dir.join("blocker");
    std::fs::write(&blocker, "not a directory").expect("write blocker");
    let json_path = dir.join("ok.json");
    let outputs = vec![
        OutputArgs::Json {
            path: json_path.display().to_string(),
        },
        OutputArgs::Yaml {
            path: blocker.join("nested.yaml").display().to_string(),
        },
    ];
    let report = GenerativeBenchmarksReport::new(scenario());
    let error = write_outputs_files_only(&report, &outputs).expect_err("yaml should fail");
    assert!(
        error
            .to_string()
            .contains("Failed to write output(s): yaml"),
        "{error}"
    );
    assert!(json_path.exists());
}

/// Directory paths resolve to per-kind default filenames.
///
/// ## WRITTEN BY AI ##
#[test]
fn directory_paths_use_kind_default() {
    let dir = temp_dir();
    let path = dir.display().to_string();
    let outputs = vec![
        OutputArgs::Yaml { path: path.clone() },
        OutputArgs::Csv { path: path.clone() },
        OutputArgs::Html { path },
    ];
    let report = GenerativeBenchmarksReport::new(scenario());
    write_outputs_files_only(&report, &outputs).expect("write outputs");
    assert!(dir.join("benchmarks.yaml").exists());
    assert!(dir.join("benchmarks.csv").exists());
    assert!(dir.join("benchmarks.html").exists());
    assert!(!dir.join("benchmarks.json").exists());
}
