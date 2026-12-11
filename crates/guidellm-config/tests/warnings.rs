//! Warning rule configuration and override behavior.

use guidellm_config::{build_run_scenario, RunSpec};

fn base_spec(metrics: Option<&str>, overrides: Vec<(String, String)>) -> RunSpec {
    RunSpec {
        backend: Some(
            "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions,validate_backend=false"
                .into(),
        ),
        tokenizer: Some("kind=huggingface_auto,model=test".into()),
        profile: Some("kind=synchronous".into()),
        constraints: vec!["kind=max_requests,count=1".into()],
        data: vec!["kind=synthetic_text,prompt_tokens=1".into()],
        metrics: metrics.map(str::to_string),
        outputs: vec!["kind=console".into()],
        overrides,
        ..Default::default()
    }
}

fn codes(scenario: &guidellm_config::BenchmarkScenario) -> Vec<&str> {
    scenario
        .spec
        .metrics
        .warnings
        .iter()
        .map(|rule| rule.code.as_str())
        .collect()
}

/// Omitting metrics.warnings keeps the six built-in rules.
///
/// ## WRITTEN BY AI ##
#[test]
fn omitted_warnings_use_the_defaults() {
    let scenario = build_run_scenario(&base_spec(None, Vec::new())).unwrap();
    assert_eq!(
        codes(&scenario),
        vec![
            "generation_delay_ttft",
            "trace_generation_delay_root_late",
            "runtime_scheduling_lag_ttft",
            "root_late",
            "dataset_incomplete",
            "error_rate",
        ]
    );
}

/// A custom warning list replaces the defaults and keeps shorthand shape.
///
/// ## WRITTEN BY AI ##
#[test]
fn custom_warnings_replace_defaults() {
    let metrics = r#"{"kind":"generative","warnings":[{"code":"slow","metric":{"name":"generation_delay"},"target":1.0}]}"#;
    let scenario = build_run_scenario(&base_spec(Some(metrics), Vec::new())).unwrap();
    assert_eq!(codes(&scenario), vec!["slow"]);
    let value = serde_json::to_value(&scenario).unwrap();
    let rule = &value["spec"]["metrics"]["warnings"][0];
    assert!(rule.get("checks").is_none());
    assert!(rule.get("operator").is_none());
    assert!(rule.get("threshold").is_none());
    assert_eq!(rule["target"], serde_json::json!(1.0));
    assert_eq!(rule["relative_to"], serde_json::Value::Null);
    assert_eq!(rule["when"], serde_json::Value::Null);
}

/// A non-default operator round-trips and negative targets are valid.
///
/// ## WRITTEN BY AI ##
#[test]
fn non_default_operator_and_negative_target_parse() {
    let metrics = r#"{"kind":"generative","warnings":[{"code":"slow","metric":{"name":"generation_delay"},"operator":"lt","target":-1.0}]}"#;
    let scenario = build_run_scenario(&base_spec(Some(metrics), Vec::new())).unwrap();
    let rule = &scenario.spec.metrics.warnings[0];
    assert_eq!(rule.operator, Some(guidellm_schemas::WarningOperator::Lt));
    assert_eq!(rule.target, Some(-1.0));

    let value = serde_json::to_value(&scenario).unwrap();
    let serialized = &value["spec"]["metrics"]["warnings"][0];
    assert_eq!(serialized["operator"], serde_json::json!("lt"));
    assert_eq!(serialized["target"], serde_json::json!(-1.0));
}

/// Invalid warning rules fail configuration validation.
///
/// ## WRITTEN BY AI ##
#[test]
fn invalid_warning_rules_are_rejected() {
    let bad_operator = r#"{"kind":"generative","warnings":[{"code":"bad","metric":{"name":"x"},"operator":"bogus","target":1.0}]}"#;
    let error = build_run_scenario(&base_spec(Some(bad_operator), Vec::new())).unwrap_err();
    assert!(error.to_string().contains("bogus"), "{error}");

    let missing_target =
        r#"{"kind":"generative","warnings":[{"code":"bad","metric":{"name":"x"}}]}"#;
    let error = build_run_scenario(&base_spec(Some(missing_target), Vec::new())).unwrap_err();
    assert!(error.to_string().contains("target"), "{error}");

    let mixed = r#"{"kind":"generative","warnings":[{"code":"bad","metric":{"name":"x"},"target":1.0,"checks":{"metric":{"name":"x"},"target":1.0}}]}"#;
    let error = build_run_scenario(&base_spec(Some(mixed), Vec::new())).unwrap_err();
    assert!(error.to_string().contains("checks"), "{error}");
}

/// An override can change a warning target and operator by path.
///
/// ## WRITTEN BY AI ##
#[test]
fn override_updates_warning_target_and_operator() {
    let metrics = r#"{"kind":"generative","warnings":[{"code":"slow","metric":{"name":"generation_delay"},"target":1.0}]}"#;
    let scenario = build_run_scenario(&base_spec(
        Some(metrics),
        vec![
            ("metrics.warnings[0].target".into(), "2.5".into()),
            ("metrics.warnings[0].operator".into(), "le".into()),
        ],
    ))
    .unwrap();
    assert_eq!(scenario.spec.metrics.warnings[0].target, Some(2.5));
    assert_eq!(
        scenario.spec.metrics.warnings[0].operator,
        Some(guidellm_schemas::WarningOperator::Le)
    );
}
