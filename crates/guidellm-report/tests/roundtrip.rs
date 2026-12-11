//! Report JSON/YAML round-trip shared by run and export.

use guidellm_config::{
    BackendArgs, BenchmarkArgs, BenchmarkScenario, DataArgs, Lenient, LenientList,
    OpenaiHttpBackendArgs, OutputArgs, ProfileArgs, SyntheticTextDataArgs, TokenizerArgs,
};
use guidellm_report::{BenchmarkConfig, GenerativeBenchmark, GenerativeBenchmarksReport};
fn sample_scenario() -> BenchmarkScenario {
    BenchmarkScenario::from_spec(BenchmarkArgs {
        backend: Lenient::known(BackendArgs::OpenaiHttp(OpenaiHttpBackendArgs {
            target: "http://localhost:8000".into(),
            model: "test".into(),
            validate_backend: false,
            ..Default::default()
        })),
        profile: Lenient::known(ProfileArgs::Synchronous {
            warmup: Default::default(),
            cooldown: Default::default(),
            rampup_duration: None,
            min_prefetch: Default::default(),
        }),
        constraints: LenientList::known(vec![]),
        tokenizer: Lenient::known(TokenizerArgs::HuggingfaceAuto {
            model: "test".into(),
        }),
        data: LenientList::known(vec![DataArgs::SyntheticText(SyntheticTextDataArgs {
            prompt_tokens: 8,
            prompt_tokens_stdev: None,
            prompt_tokens_min: None,
            prompt_tokens_max: None,
            output_tokens: Some(4),
            output_tokens_stdev: None,
            output_tokens_min: None,
            output_tokens_max: None,
            first_prompt_tokens: None,
            first_prompt_tokens_stdev: None,
            first_prompt_tokens_min: None,
            first_prompt_tokens_max: None,
            first_output_tokens: None,
            first_output_tokens_stdev: None,
            first_output_tokens_min: None,
            first_output_tokens_max: None,
            delay: None,
            delay_stdev: None,
            delay_min: None,
            delay_max: None,
            turns: 1,
            branches: vec![],
            tool_call_turns: vec![],
            server_tool_call_turns: vec![],
            tools: None,
            tool_response_tokens: None,
            tool_response_tokens_stdev: None,
            tool_response_tokens_min: None,
            tool_response_tokens_max: None,
            filler: guidellm_config::FillerKind::Zipf,
            filler_path: None,
        })]),
        outputs: LenientList::known(vec![OutputArgs::Json {
            path: "benchmarks.json".into(),
        }]),
        data_column_mapper: None,
        data_loader: None,
        data_preprocessors: vec![],
        data_finalizer: None,
        metrics: Default::default(),
        seed: 42,
    })
}

/// JSON then YAML round-trip preserves schema version and metrics.
///
/// ## WRITTEN BY AI ##
#[test]
fn json_yaml_roundtrip() {
    let json_path = write_sample();
    let yaml_path = json_path.with_file_name("benchmarks.yaml");
    check_roundtrip(&json_path, &yaml_path);
}

fn write_sample() -> std::path::PathBuf {
    let mut report = GenerativeBenchmarksReport::new(sample_scenario());
    report.benchmarks.push(GenerativeBenchmark {
        type_: "generative_benchmark".into(),
        config: BenchmarkConfig {
            id_: "id".into(),
            run_id: "abc".into(),
            run_index: 0,
            strategy: serde_json::json!({"type_": "synchronous"}),
            constraints: serde_json::json!({}),
            sample_size: None,
            warmup: Default::default(),
            cooldown: Default::default(),
            prefer_response_metrics: true,
            slo: None,
            confidence: Some(0.95),
            profile: serde_json::json!({"kind": "synchronous", "rampup_duration": 0.0}),
            requests: serde_json::json!({"data": []}),
            backend: serde_json::json!({"kind": "openai_http"}),
            environment: serde_json::json!({}),
            warnings: Vec::new(),
        },
        scheduler_state: Default::default(),
        scheduler_metrics: Default::default(),
        metrics: Default::default(),
        requests: Default::default(),
        start_time: 0.0,
        end_time: 0.0,
        duration: 0.0,
        warmup_duration: 0.0,
        cooldown_duration: 0.0,
        warnings: Vec::new(),
    });

    let dir = std::env::temp_dir().join("guidellm_report_test");
    let _ = std::fs::create_dir_all(&dir);
    let json_path = dir.join("benchmarks.json");

    report.save_file(&json_path, "json").unwrap();
    json_path
}

fn check_roundtrip(json_path: &std::path::Path, yaml_path: &std::path::Path) {
    let raw =
        serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(json_path).unwrap())
            .unwrap();
    assert_eq!(raw["metadata"]["version"], 2);
    assert_eq!(raw["config"]["spec"]["seed"]["kind"], "static");
    assert_eq!(raw["config"]["spec"]["seed"]["value"], 42);
    assert_eq!(raw["benchmarks"][0]["type_"], "generative_benchmark");
    assert_eq!(
        raw["benchmarks"][0]["config"]["strategy"]["type_"],
        "synchronous"
    );
    assert!(
        raw["benchmarks"][0]["metrics"]["request_latency"]["successful"]["percentiles"]["p50"]
            .is_number()
    );
    assert!(raw["benchmarks"][0]["requests"]["total"].is_null());
    assert_eq!(
        raw["config"]["spec"]["profile"]["rampup_duration"],
        serde_json::json!(0.0)
    );

    let loaded = GenerativeBenchmarksReport::load_file(json_path, Some("json")).unwrap();
    assert_eq!(loaded.metadata.version, 2);
    assert_eq!(loaded.benchmarks.len(), 1);
    assert_eq!(loaded.benchmarks[0].type_, "generative_benchmark");
    assert_eq!(loaded.config.spec.seed, 42);

    loaded.save_file(yaml_path, "yaml").unwrap();
    let loaded_yaml = GenerativeBenchmarksReport::load_file(yaml_path, Some("yaml")).unwrap();
    assert_eq!(loaded_yaml.benchmarks[0].config.run_id, "abc");
    assert_eq!(loaded_yaml.metadata.python_version, "rust");
}

/// Rust JSON passes Python `model_validate`, and the Python dump loads here.
///
/// Skipped when the sibling checkout is not importable.
///
/// ## WRITTEN BY AI ##
#[test]
fn python_model_validate_and_rust_load() {
    let py =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../guidellm/.venv/bin/python");
    if !py.is_file() {
        return;
    }
    let json_path = write_sample();
    let dumped = json_path.with_file_name("python_dump.json");
    let script = r#"
import json, sys
from guidellm.benchmark.schemas.report import GenerativeBenchmarksReport
report = GenerativeBenchmarksReport.model_validate_json(open(sys.argv[1]).read())
json.dump(report.model_dump(mode="json"), open(sys.argv[2], "w"))
"#;
    let status = std::process::Command::new(&py)
        .args([
            "-c",
            script,
            json_path.to_str().unwrap(),
            dumped.to_str().unwrap(),
        ])
        .status()
        .expect("python");
    assert!(status.success(), "Python model_validate failed");
    let loaded = GenerativeBenchmarksReport::load_file(&dumped, Some("json")).unwrap();
    assert_eq!(loaded.benchmarks[0].type_, "generative_benchmark");
    assert_eq!(loaded.config.spec.seed, 42);
}

/// JSON then YAML round-trip preserves the users profile and strategy fields.
///
/// ## WRITTEN BY AI ##
#[test]
fn json_yaml_roundtrip_preserves_users_profile() {
    let mut scenario = sample_scenario();
    scenario.spec.profile = Lenient::known(ProfileArgs::Users(guidellm_config::UsersProfileArgs {
        users: vec![2, 4, 8],
        warmup: Default::default(),
        cooldown: Default::default(),
        rampup_duration: Some(10.0),
        min_prefetch: Default::default(),
    }));
    let mut report = GenerativeBenchmarksReport::new(scenario);
    report.benchmarks.push(GenerativeBenchmark {
        type_: "generative_benchmark".into(),
        config: BenchmarkConfig {
            id_: "id".into(),
            run_id: "abc".into(),
            run_index: 0,
            strategy: serde_json::json!({
                "type_": "users",
                "users": 8,
                "rampup_duration": 10.0
            }),
            constraints: serde_json::json!({}),
            sample_size: None,
            warmup: Default::default(),
            cooldown: Default::default(),
            prefer_response_metrics: true,
            slo: None,
            confidence: Some(0.95),
            profile: serde_json::json!({"kind": "users"}),
            requests: serde_json::json!({"data": []}),
            backend: serde_json::json!({"kind": "openai_http"}),
            environment: serde_json::json!({}),
            warnings: Vec::new(),
        },
        scheduler_state: Default::default(),
        scheduler_metrics: Default::default(),
        metrics: Default::default(),
        requests: Default::default(),
        start_time: 0.0,
        end_time: 0.0,
        duration: 0.0,
        warmup_duration: 0.0,
        cooldown_duration: 0.0,
        warnings: Vec::new(),
    });

    let dir = std::env::temp_dir().join("guidellm_report_users_test");
    let _ = std::fs::create_dir_all(&dir);
    let json_path = dir.join("users.json");
    report.save_file(&json_path, "json").unwrap();

    let raw =
        serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(&json_path).unwrap())
            .unwrap();
    let spec_profile = &raw["config"]["spec"]["profile"];
    assert_eq!(spec_profile["kind"], "users");
    assert_eq!(spec_profile["users"], serde_json::json!([2, 4, 8]));
    assert!(spec_profile.get("think_time").is_none());

    let loaded = GenerativeBenchmarksReport::load_file(&json_path, Some("json")).unwrap();
    let yaml_path = dir.join("users.yaml");
    loaded.save_file(&yaml_path, "yaml").unwrap();
    let from_yaml = GenerativeBenchmarksReport::load_file(&yaml_path, Some("yaml")).unwrap();
    let strategy = &from_yaml.benchmarks[0].config.strategy;
    assert_eq!(strategy["type_"], "users");
    assert_eq!(strategy["users"], 8);
    assert_eq!(strategy["rampup_duration"], 10.0);
    assert!(strategy.get("think_time").is_none());
}

/// Structured warnings survive JSON/YAML, and legacy strings load as records.
///
/// ## WRITTEN BY AI ##
#[test]
fn warnings_round_trip_and_legacy_strings_load() {
    let json_path = write_sample();
    let dir = json_path
        .parent()
        .expect("sample report directory")
        .to_path_buf();
    let text = std::fs::read_to_string(&json_path).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
    value["benchmarks"][0]["warnings"] = serde_json::json!([{
        "code": "slow",
        "message": "mean generation delay was 1.000s",
        "observed": 1.0,
        "operator": "gt",
        "target": 0.5,
        "unit": "seconds",
        "sample_count": 1,
        "note": "note"
    }]);
    let structured_path = dir.join("warnings_structured.json");
    std::fs::write(
        &structured_path,
        serde_json::to_string_pretty(&value).unwrap(),
    )
    .unwrap();

    let loaded = GenerativeBenchmarksReport::load_file(&structured_path, Some("json")).unwrap();
    assert_eq!(loaded.benchmarks[0].warnings.len(), 1);
    assert_eq!(loaded.benchmarks[0].warnings[0].code, "slow");
    assert_eq!(
        loaded.benchmarks[0].warnings[0].operator,
        guidellm_schemas::WarningOperator::Gt
    );
    assert_eq!(loaded.benchmarks[0].warnings[0].target, 0.5);
    let structured = std::fs::read_to_string(&structured_path).unwrap();
    assert!(structured.contains("\"operator\""));
    assert!(structured.contains("\"target\""));
    assert!(!structured.contains("\"threshold\""));

    let yaml_path = dir.join("warnings_structured.yaml");
    loaded.save_file(&yaml_path, "yaml").unwrap();
    let reloaded = GenerativeBenchmarksReport::load_file(&yaml_path, Some("yaml")).unwrap();
    assert_eq!(
        reloaded.benchmarks[0].warnings[0].message,
        "mean generation delay was 1.000s"
    );

    value["benchmarks"][0]["warnings"] = serde_json::json!(["old message"]);
    let legacy_path = dir.join("warnings_legacy.json");
    std::fs::write(&legacy_path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
    let legacy = GenerativeBenchmarksReport::load_file(&legacy_path, Some("json")).unwrap();
    assert_eq!(legacy.benchmarks[0].warnings[0].code, "legacy");
    assert_eq!(legacy.benchmarks[0].warnings[0].message, "old message");
}
