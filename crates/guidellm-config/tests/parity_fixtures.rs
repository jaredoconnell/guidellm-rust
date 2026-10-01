//! Docs and AGENTS CLI examples resolved to exact scenario JSON.

use std::fs;
use std::path::Path;

use guidellm_config::{build_run_scenario, RunSpec};
use serde_json::{json, Value};

fn load_spec(dir: &Path) -> RunSpec {
    let input: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("input.json")).unwrap()).unwrap();
    let strings = |key: &str| -> Vec<String> {
        input
            .get(key)
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect()
            })
            .unwrap_or_default()
    };
    let overrides = input
        .get("overrides")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|pair| {
                    let pair = pair.as_array().unwrap();
                    (
                        pair[0].as_str().unwrap().to_string(),
                        pair[1].as_str().unwrap().to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    RunSpec {
        config: None,
        backend: input
            .get("backend")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        tokenizer: input
            .get("tokenizer")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        profile: input
            .get("profile")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        constraints: strings("constraints"),
        data: strings("data"),
        data_column_mapper: input
            .get("data_column_mapper")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        data_loader: input
            .get("data_loader")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        data_preprocessors: strings("data_preprocessors"),
        data_finalizer: input
            .get("data_finalizer")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        metrics: input
            .get("metrics")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        seed: input
            .get("seed")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        labels: strings("labels"),
        outputs: strings("outputs"),
        overrides,
    }
}

/// Supported docs examples resolve to the checked-in scenario JSON.
///
/// ## WRITTEN BY AI ##
#[test]
fn supported_docs_examples_match_golden() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity/supported");
    let mut saw = 0u32;
    for entry in fs::read_dir(&root).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        saw += 1;
        let scenario = build_run_scenario(&load_spec(&dir)).unwrap_or_else(|e| {
            panic!("{}: {e}", dir.display());
        });
        let actual = serde_json::to_value(&scenario).unwrap();
        let expected_path = dir.join("expected_scenario.json");
        if std::env::var("GUIDELLM_WRITE_GOLDENS").is_ok() {
            fs::write(
                &expected_path,
                serde_json::to_string_pretty(&actual).unwrap() + "\n",
            )
            .unwrap();
            continue;
        }
        let expected: Value = serde_json::from_str(&fs::read_to_string(&expected_path).unwrap())
            .unwrap_or_else(|e| panic!("{}: {e}", expected_path.display()));
        assert_eq!(actual, expected, "{}", dir.display());
    }
    assert!(saw >= 9, "expected the docs golden corpus");
}

/// Unsupported docs feature classes fail parse or validation.
///
/// ## WRITTEN BY AI ##
#[test]
fn unsupported_docs_examples_error() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity/unsupported");
    let mut saw = 0u32;
    for entry in fs::read_dir(&root).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        saw += 1;
        let err = build_run_scenario(&load_spec(&dir)).unwrap_err();
        let spec: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("expected_error.json")).unwrap())
                .unwrap();
        let needle = spec["contains"].as_str().unwrap();
        assert!(
            err.to_string().contains(needle),
            "{}: error `{err}` missing `{needle}`",
            dir.display()
        );
    }
    assert!(saw >= 3, "expected unsupported feature exemplars");
}

/// Scenario files accept kebab-case keys.
///
/// ## WRITTEN BY AI ##
#[test]
fn scenario_yaml_normalizes_kebab_keys() {
    let dir = std::env::temp_dir().join("guidellm_scenario_kebab");
    let _ = fs::create_dir_all(&dir);
    let path = dir.join("scenario.yaml");
    fs::write(
        &path,
        r#"
spec:
  backend:
    kind: openai_http
    target: http://localhost:8000
    request-format: /v1/completions
    validate-backend: false
  profile:
    kind: synchronous
  data:
    - kind: synthetic_text
      prompt-tokens: 4
      output-tokens: 2
"#,
    )
    .unwrap();
    let scenario = guidellm_config::BenchmarkScenario::load_file(&path).unwrap();
    assert_eq!(
        scenario.spec.backend.as_openai().request_format,
        guidellm_config::RequestFormat::Completions
    );
    match &scenario.spec.data[0] {
        guidellm_config::DataArgs::SyntheticText(s) => {
            assert_eq!(s.prompt_tokens, 4);
            assert_eq!(s.output_tokens, Some(2));
        }
        _ => panic!("expected synthetic_text"),
    }
}

/// Invalid specs fail closed.
///
/// ## WRITTEN BY AI ##
#[test]
fn validation_matrix() {
    let base = |profile: Option<&str>, constraints: &[&str], data: &str, format: &str| {
        let mut spec = RunSpec {
            backend: Some(format!(
                "kind=openai_http,target=http://localhost:8000,request_format={format},validate_backend=false"
            )),
            profile: profile.map(|s| s.to_string()),
            data: vec![data.into()],
            data_column_mapper: None,
            constraints: constraints.iter().map(|s| (*s).to_string()).collect(),
            outputs: vec!["kind=console".into()],
            ..Default::default()
        };
        if profile.is_none() {
            spec.profile = Some("kind=synchronous".into());
        }
        spec
    };
    let bare = base(
        None,
        &["kind=max_duration"],
        "kind=synthetic_text,prompt_tokens=1",
        "/v1/chat/completions",
    );
    assert!(build_run_scenario(&bare)
        .unwrap_err()
        .to_string()
        .contains("seconds"));
    let streams = RunSpec {
        backend: Some(
            "kind=openai_http,target=http://localhost:8000,validate_backend=false".into(),
        ),
        profile: Some("kind=concurrent".into()),
        data: vec!["kind=synthetic_text,prompt_tokens=1".into()],
        data_column_mapper: None,
        outputs: vec!["kind=console".into()],
        ..Default::default()
    };
    assert!(build_run_scenario(&streams)
        .unwrap_err()
        .to_string()
        .contains("streams"));
    let fmt = base(
        None,
        &[],
        "kind=synthetic_text,prompt_tokens=1",
        "/v1/embeddings",
    );
    assert_eq!(
        build_run_scenario(&fmt)
            .unwrap()
            .spec
            .backend
            .as_openai()
            .request_format,
        guidellm_config::RequestFormat::Embeddings
    );
    let history = base(
        None,
        &[],
        "kind=synthetic_text,prompt_tokens=1",
        "/v1/chat/completions",
    );
    let mut history = history;
    history.backend = Some(
        "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions,server_history=true,validate_backend=false"
            .into(),
    );
    assert!(build_run_scenario(&history)
        .unwrap_err()
        .to_string()
        .contains("server_history"));
    let window = base(
        None,
        &["kind=max_error_rate,rate=0.05,window=0"],
        "kind=synthetic_text,prompt_tokens=1",
        "/v1/chat/completions",
    );
    assert!(build_run_scenario(&window)
        .unwrap_err()
        .to_string()
        .contains("window"));
    let _ = json!({});
}
