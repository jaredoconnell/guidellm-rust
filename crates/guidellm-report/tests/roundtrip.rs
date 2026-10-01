//! Report JSON/YAML round-trip shared by run and export.

use guidellm_config::{
    BackendArgs, BenchmarkArgs, BenchmarkScenario, DataArgs, OpenaiHttpBackendArgs, OutputArgs,
    ProfileArgs, SyntheticTextDataArgs, TokenizerArgs,
};
use guidellm_report::{GenerativeBenchmark, GenerativeBenchmarksReport};
use guidellm_schemas::GenerativeMetrics;
fn sample_scenario() -> BenchmarkScenario {
    BenchmarkScenario::from_spec(BenchmarkArgs {
        backend: BackendArgs::OpenaiHttp(OpenaiHttpBackendArgs {
            target: "http://localhost:8000".into(),
            model: "test".into(),
            validate_backend: false,
            ..Default::default()
        }),
        profile: ProfileArgs::Synchronous {
            warmup: Default::default(),
            cooldown: Default::default(),
            rampup_duration: None,
        },
        constraints: vec![],
        tokenizer: TokenizerArgs::HuggingfaceAuto {
            model: "test".into(),
        },
        data: vec![DataArgs::SyntheticText(SyntheticTextDataArgs {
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
        })],
        outputs: vec![OutputArgs::Json {
            path: "benchmarks.json".into(),
        }],
        data_column_mapper: None,
        data_loader: None,
        metrics: Default::default(),
        seed: 42,
    })
}

/// JSON then YAML round-trip preserves schema version and metrics.
///
/// ## WRITTEN BY AI ##
#[test]
fn json_yaml_roundtrip() {
    let mut report = GenerativeBenchmarksReport::new(sample_scenario());
    report.benchmarks.push(GenerativeBenchmark {
        run_id: "abc".into(),
        run_index: 0,
        strategy: serde_json::json!({"kind":"synchronous","streams":1}),
        start_time: None,
        end_time: None,
        duration: None,
        warmup_duration: None,
        cooldown_duration: None,
        requests: Default::default(),
        scheduler_metrics: Default::default(),
        metrics: GenerativeMetrics {
            requests_per_second: 1.5,
            ..Default::default()
        },
    });

    let dir = std::env::temp_dir().join("guidellm_report_test");
    let _ = std::fs::create_dir_all(&dir);
    let json_path = dir.join("benchmarks.json");
    let yaml_path = dir.join("benchmarks.yaml");

    report.save_file(&json_path, Some("json")).unwrap();
    let loaded = GenerativeBenchmarksReport::load_file(&json_path, Some("json")).unwrap();
    assert_eq!(loaded.metadata.version, 2);
    assert_eq!(loaded.benchmarks.len(), 1);
    assert_eq!(loaded.benchmarks[0].metrics.requests_per_second, 1.5);

    loaded.save_file(&yaml_path, Some("yaml")).unwrap();
    let loaded_yaml = GenerativeBenchmarksReport::load_file(&yaml_path, Some("yaml")).unwrap();
    assert_eq!(loaded_yaml.benchmarks[0].run_id, "abc");
    assert_eq!(loaded_yaml.metadata.python_version, "rust");
}
