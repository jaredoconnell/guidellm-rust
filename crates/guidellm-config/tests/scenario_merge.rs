//! Scenario stacking and merge semantics.
//!
//! ## WRITTEN BY AI ##

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use guidellm_config::{
    load_scenario_value, merge_config_values, merge_scenario_files, resolve_scenario_path,
    ScenarioError,
};
use serde_json::json;

static COUNTER: AtomicU32 = AtomicU32::new(0);

fn temp_dir() -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("guidellm-scenario-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_file(dir: &Path, name: &str, contents: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, contents).expect("write temp scenario");
    path
}

/// Same-kind dicts merge recursively; differing `kind` replaces the object.
///
/// ## WRITTEN BY AI ##
#[test]
fn merge_is_deep_and_kind_aware() {
    let base = json!({
        "spec": {"backend": {"kind": "openai_http", "target": "a", "model": "m"}, "seed": 1},
        "metadata": {"labels": {"team": "a"}}
    });
    let overlay = json!({
        "spec": {"backend": {"kind": "openai_http", "target": "b"}, "profile": {"kind": "concurrent"}}
    });
    let merged = merge_config_values(base, &overlay);
    assert_eq!(merged["spec"]["backend"]["target"], json!("b"));
    assert_eq!(merged["spec"]["backend"]["model"], json!("m"));
    assert_eq!(merged["spec"]["seed"], json!(1));
    assert_eq!(merged["metadata"]["labels"]["team"], json!("a"));

    let changed = json!({"spec": {"backend": {"kind": "other", "target": "c"}}});
    let replaced = merge_config_values(merged, &changed);
    assert_eq!(replaced["spec"]["backend"]["target"], json!("c"));
    assert!(replaced["spec"]["backend"].get("model").is_none());
}

/// Lists and scalars replace wholesale; BLANK values are skipped at depth.
///
/// ## WRITTEN BY AI ##
#[test]
fn merge_replaces_lists_and_skips_blank() {
    let base = json!({"spec": {"constraints": [{"kind": "max_duration"}], "seed": 1}});
    let overlay = json!({
        "spec": {
            "constraints": [{"kind": "max_requests"}],
            "seed": "__GUIDELLM_BLANK__"
        }
    });
    let merged = merge_config_values(base, &overlay);
    assert_eq!(
        merged["spec"]["constraints"],
        json!([{"kind": "max_requests"}])
    );
    assert_eq!(merged["spec"]["seed"], json!(1));
}

/// Files merge left-to-right and record one `includes` entry per file.
///
/// ## WRITTEN BY AI ##
#[test]
fn files_merge_left_to_right_and_record_includes() {
    let dir = temp_dir();
    let first = write_file(
        &dir,
        "a.yaml",
        "metadata:\n  labels:\n    team: a\nspec:\n  seed: 1\n  outputs:\n    - kind: json\n",
    );
    let second = write_file(
        &dir,
        "b.yaml",
        "metadata:\n  labels:\n    team: b\nspec:\n  seed: 2\n",
    );
    let merged = merge_scenario_files(&[first, second]).expect("merge files");
    assert_eq!(merged["spec"]["seed"], json!(2));
    assert_eq!(merged["spec"]["outputs"][0]["kind"], json!("json"));
    let includes = merged["metadata"]["includes"].as_array().expect("includes");
    assert_eq!(includes.len(), 2);
    assert_eq!(includes[0]["scenario"], json!("a.yaml"));
    assert_eq!(includes[0]["metadata"]["labels"]["team"], json!("a"));
    assert_eq!(includes[1]["scenario"], json!("b.yaml"));
    assert_eq!(includes[1]["metadata"]["labels"]["team"], json!("b"));
}

/// A legacy `metadata.config_files` list is spliced into `includes`.
///
/// ## WRITTEN BY AI ##
#[test]
fn config_files_are_spliced_into_includes() {
    let dir = temp_dir();
    let first = write_file(
        &dir,
        "one.yaml",
        "metadata:\n  config_files:\n    - scenario: legacy.yaml\n      metadata: {}\nspec:\n  seed: 1\n",
    );
    let second = write_file(&dir, "two.yaml", "spec:\n  seed: 2\n");
    let merged = merge_scenario_files(&[first, second]).expect("merge");
    let includes = merged["metadata"]["includes"].as_array().expect("includes");
    assert_eq!(includes.len(), 2);
    assert_eq!(includes[0]["scenario"], json!("legacy.yaml"));
    assert_eq!(includes[1]["scenario"], json!("two.yaml"));
}

/// Report files expose their embedded `config` document.
///
/// ## WRITTEN BY AI ##
#[test]
fn report_config_is_unwrapped() {
    let dir = temp_dir();
    let path = write_file(
        &dir,
        "report.json",
        r#"{"config": {"spec": {"seed": 5}, "benchmarks": [null]}, "benchmarks": []}"#,
    );
    let value = load_scenario_value(&path).expect("unwrap config");
    assert_eq!(value["spec"]["seed"], json!(5));
    assert!(value.get("config").is_none());
    assert_eq!(value["benchmarks"], json!([null]));
}

/// An unknown bare name fails with the upstream message.
///
/// ## WRITTEN BY AI ##
#[test]
fn unknown_scenario_name_errors() {
    let missing = temp_dir().join("does-not-exist.yaml");
    let error = resolve_scenario_path(&missing).unwrap_err();
    assert!(matches!(error, ScenarioError::Config(_)));
    assert_eq!(
        error.to_string(),
        format!("Scenario '{}' not found.", missing.display())
    );
}

/// Only JSON/YAML suffixes are accepted.
///
/// ## WRITTEN BY AI ##
#[test]
fn unsupported_suffix_errors() {
    let dir = temp_dir();
    let path = write_file(&dir, "config.toml", "spec = {}");
    let error = load_scenario_value(&path).unwrap_err();
    assert_eq!(error.to_string(), "Unsupported scenario file format: .toml");
}
