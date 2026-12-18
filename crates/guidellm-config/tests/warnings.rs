//! Warning rule configuration and override behavior.

use guidellm_config::{build_run_scenario, RunSpec};
use guidellm_schemas::{WarningCheckMatch, WarningCheckNode};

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

/// A nested checks tree parses through `--metrics` and round-trips.
///
/// ## WRITTEN BY AI ##
#[test]
fn checks_tree_parses_and_round_trips() {
    let metrics = r#"{"kind":"generative","warnings":[{"code":"compound","checks":{"match":"all","checks":[{"metric":{"name":"generation_delay"},"relative_to":{"name":"time_to_first_token_ms.total","statistic":"mean","scale":0.001},"target":0.01},{"match":"any","checks":[{"metric":{"name":"root_dispatch_delay","statistic":"mean"},"target":0.25},{"metric":{"name":"root_dispatch_delay","statistic":"p95"},"target":0.75}]}]}}]}"#;
    let scenario = build_run_scenario(&base_spec(Some(metrics), Vec::new())).unwrap();
    let rule = &scenario.spec.metrics.warnings[0];
    assert_eq!(rule.code, "compound");
    assert!(rule.metric.is_none());
    assert!(rule.operator.is_none());
    assert!(rule.target.is_none());

    let Some(WarningCheckNode::Group(outer)) = &rule.checks else {
        panic!("expected an outer group");
    };
    assert_eq!(outer.match_, WarningCheckMatch::All);
    assert!(matches!(outer.checks[0], WarningCheckNode::Comparison(_)));
    let WarningCheckNode::Group(inner) = &outer.checks[1] else {
        panic!("expected a nested group");
    };
    assert_eq!(inner.match_, WarningCheckMatch::Any);

    let value = serde_json::to_value(&scenario).unwrap();
    let serialized = &value["spec"]["metrics"]["warnings"][0];
    assert!(serialized["metric"].is_null());
    assert!(serialized["relative_to"].is_null());
    assert!(serialized["target"].is_null());
    assert!(serialized.get("operator").is_none());
    assert!(serialized["checks"]["checks"][1]["match"].is_string());

    let reloaded: guidellm_schemas::WarningRuleArgs =
        serde_json::from_value(serialized.clone()).unwrap();
    assert_eq!(&reloaded, rule);
}

/// An override can reach a target nested inside the checks tree.
///
/// ## WRITTEN BY AI ##
#[test]
fn override_updates_a_nested_check_target() {
    let metrics = r#"{"kind":"generative","warnings":[{"code":"compound","checks":{"match":"any","checks":[{"metric":{"name":"root_dispatch_delay","statistic":"mean"},"target":0.25},{"metric":{"name":"root_dispatch_delay","statistic":"p95"},"target":0.75}]}}]}"#;
    let scenario = build_run_scenario(&base_spec(
        Some(metrics),
        vec![(
            "metrics.warnings[0].checks.checks[0].target".into(),
            "0.5".into(),
        )],
    ))
    .unwrap();

    let Some(WarningCheckNode::Group(group)) = &scenario.spec.metrics.warnings[0].checks else {
        panic!("expected a group");
    };
    let WarningCheckNode::Comparison(first) = &group.checks[0] else {
        panic!("expected a comparison");
    };
    assert_eq!(first.target, 0.5);
}
