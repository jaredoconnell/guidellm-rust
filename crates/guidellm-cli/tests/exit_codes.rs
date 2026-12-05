//! CLI exit codes and `config` output shape.
//!
//! ## WRITTEN BY AI ##

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

static COUNTER: AtomicU32 = AtomicU32::new(0);

fn guidellm(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_guidellm"))
        .args(args)
        .output()
        .expect("run guidellm")
}

fn temp_dir() -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("guidellm-cli-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_file(dir: &Path, name: &str, contents: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, contents).expect("write file");
    path
}

const DATA: &str = r#"{"kind":"synthetic_text","prompt_tokens":1,"output_tokens":1}"#;

/// A malformed ArgString value exits 2 (Click usage error).
///
/// ## WRITTEN BY AI ##
#[test]
fn malformed_argstring_exits_two() {
    let output = guidellm(&["run", "--backend", "kind=openai_http,target=[0"]);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A validation failure exits 1.
///
/// ## WRITTEN BY AI ##
#[test]
fn validation_error_exits_one() {
    let output = guidellm(&[
        "run",
        "--backend",
        "kind=openai_http,target=http://localhost:8000",
        "--profile",
        "kind=concurrent",
        "--data",
        DATA,
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// An unknown scenario path exits 1 with the upstream message.
///
/// ## WRITTEN BY AI ##
#[test]
fn unknown_scenario_path_exits_one() {
    let missing = temp_dir().join("does-not-exist.yaml");
    let path = missing.display().to_string();
    let output = guidellm(&[
        "run",
        "--config",
        &path,
        "--backend",
        "kind=openai_http,target=http://localhost:8000",
        "--profile",
        "kind=synchronous",
        "--data",
        DATA,
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&format!("Scenario '{path}' not found.")),
        "{stderr}"
    );
}

/// `config` writes YAML for only the supplied values.
///
/// ## WRITTEN BY AI ##
#[test]
fn config_writes_yaml_without_defaults() {
    let output = guidellm(&[
        "config",
        "--backend",
        "kind=openai_http,target=http://localhost:8000,model=m",
        "--profile",
        "kind=synchronous",
        "--data",
        DATA,
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("spec:"), "{stdout}");
    assert!(stdout.contains("kind: openai_http"), "{stdout}");
    assert!(stdout.contains("model: m"), "{stdout}");
    assert!(!stdout.contains("timeout_connect"), "{stdout}");
    assert!(!stdout.contains("benchmarks:"), "{stdout}");
}

/// `config` masks API keys.
///
/// ## WRITTEN BY AI ##
#[test]
fn config_masks_api_key() {
    let output = guidellm(&[
        "config",
        "--backend",
        "kind=openai_http,target=http://localhost:8000,api_key=supersecret",
        "--profile",
        "kind=synchronous",
        "--data",
        DATA,
    ]);
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("**********"), "{stdout}");
    assert!(!stdout.contains("supersecret"), "{stdout}");
}

/// `config` with a malformed value exits 2.
///
/// ## WRITTEN BY AI ##
#[test]
fn config_malformed_exits_two() {
    let output = guidellm(&["config", "--backend", "kind=openai_http,target=[0"]);
    assert_eq!(output.status.code(), Some(2));
}

/// Stacked `--config` files merge in order.
///
/// ## WRITTEN BY AI ##
#[test]
fn config_files_stack_in_order() {
    let dir = temp_dir();
    let first = write_file(
        &dir,
        "a.yaml",
        "spec:\n  backend:\n    kind: openai_http\n    target: http://a\n  profile:\n    kind: synchronous\n  data:\n    - kind: synthetic_text\n      prompt_tokens: 7\n      output_tokens: 1\n",
    );
    let second = write_file(&dir, "b.yaml", "spec:\n  backend:\n    target: http://b\n");
    let output = guidellm(&[
        "config",
        "-c",
        &first.display().to_string(),
        "-c",
        &second.display().to_string(),
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("target: http://b"), "{stdout}");
    assert!(stdout.contains("prompt_tokens: 7"), "{stdout}");
}
