//! Console tables for Python/Rust side-by-side comparison.

use guidellm_config::{
    BackendArgs, BenchmarkArgs, BenchmarkScenario, DataArgs, OpenaiHttpBackendArgs, OutputArgs,
    ProfileArgs, SyntheticTextDataArgs, TokenizerArgs,
};
use guidellm_report::{print_console_report_to, GenerativeBenchmark, GenerativeBenchmarksReport};
use guidellm_schemas::{DistributionStats, GenerativeMetrics, StatusMetrics};

fn sample_report() -> GenerativeBenchmarksReport {
    let mut report = GenerativeBenchmarksReport::new(BenchmarkScenario::from_spec(BenchmarkArgs {
        backend: BackendArgs::OpenaiHttp(OpenaiHttpBackendArgs {
            target: "http://localhost:8000".into(),
            model: "test".into(),
            validate_backend: false,
            ..Default::default()
        }),
        profile: ProfileArgs::Concurrent {
            streams: vec![1, 5],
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
        outputs: vec![OutputArgs::Console],
        data_column_mapper: None,
        data_loader: None,
        metrics: Default::default(),
        seed: 42,
    }));

    let mut percentiles = serde_json::Map::new();
    percentiles.insert("p95".into(), serde_json::json!(42.0));
    let latency = DistributionStats {
        count: 10,
        mean: Some(20.0),
        median: Some(18.0),
        min: Some(10.0),
        max: Some(50.0),
        percentiles,
        mean_ci: None,
    };

    report.benchmarks.push(GenerativeBenchmark {
        run_id: "r1".into(),
        run_index: 0,
        strategy: serde_json::json!({"kind":"concurrent","streams":1}),
        start_time: Some(1_700_000_000.0),
        end_time: Some(1_700_000_003.0),
        duration: Some(2.8),
        warmup_duration: Some(0.0),
        cooldown_duration: Some(0.0),
        requests: Default::default(),
        scheduler_metrics: Default::default(),
        metrics: GenerativeMetrics {
            successful: StatusMetrics {
                request_count: 10,
                input_tokens: 100,
                output_tokens: 50,
                input_tokens_per_request: DistributionStats {
                    count: 10,
                    mean: Some(10.0),
                    median: Some(10.0),
                    ..Default::default()
                },
                output_tokens_per_request: DistributionStats {
                    count: 10,
                    mean: Some(5.0),
                    median: Some(5.0),
                    ..Default::default()
                },
                request_latency_ms: latency.clone(),
                time_to_first_token_ms: latency.clone(),
                time_to_first_output_token_ms: latency.clone(),
                time_per_output_token_ms: latency.clone(),
                inter_token_latency_ms: latency,
                ..Default::default()
            },
            incomplete: StatusMetrics {
                request_count: 1,
                input_tokens: 5,
                output_tokens: 2,
                ..Default::default()
            },
            total: StatusMetrics {
                request_count: 11,
                input_tokens: 105,
                output_tokens: 52,
                ..Default::default()
            },
            requests_per_second: 3.5,
            input_tokens_per_second: 35.0,
            output_tokens_per_second: 17.5,
            tokens_per_second: 52.5,
            duration_seconds: 2.8,
            ..Default::default()
        },
    });
    report
}

/// Console output includes Python-matching table titles for comparison.
///
/// ## WRITTEN BY AI ##
#[test]
fn console_includes_python_table_titles() {
    let report = sample_report();
    let mut buf = Vec::new();
    print_console_report_to(&mut buf, &report).unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(text.contains("Run Summary Info"));
    assert!(text.contains("Text Metrics Statistics (Completed Requests)"));
    assert!(text.contains("Request Token Statistics (Completed Requests)"));
    assert!(text.contains("Request Latency Statistics (Completed Requests)"));
    assert!(text.contains("Server Throughput Statistics (All Requests)"));
    assert!(text.contains("concurrent@1"));
    assert!(text.contains("TTFT"));
    assert!(text.contains("TPOT"));
}

/// Checked-in Python-shaped report loads and prints console tables.
///
/// ## WRITTEN BY AI ##
#[test]
fn console_from_python_shaped_fixture() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/parity/python_shaped_minimal.json"
    );
    let text = std::fs::read_to_string(path).unwrap();
    let loaded = guidellm_report::load_report_for_export(path).unwrap();
    let paths = loaded
        .write_outputs(&[guidellm_config::OutputArgs::Console])
        .unwrap();
    assert!(paths.is_empty());
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut buf = Vec::new();
    guidellm_report::print_console_from_json_value_to(&mut buf, &value).unwrap();
    let out = String::from_utf8(buf).unwrap();
    assert!(out.contains("Run Summary Info"));
    assert!(out.contains("synchronous"));
    assert!(report_has_request_buckets(&value));
}

/// Run summary lists each finalized output after the tables, Python-style.
///
/// ## WRITTEN BY AI ##
#[test]
fn generated_outputs_follow_console_report() {
    let outputs = vec![
        guidellm_report::GeneratedOutput {
            kind: "console".into(),
            value: "printed to console".into(),
        },
        guidellm_report::GeneratedOutput {
            kind: "json".into(),
            value: "benchmarks.json".into(),
        },
    ];
    let mut buf = Vec::new();
    guidellm_report::print_generated_outputs_to(&mut buf, Some(2), &outputs).unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(text.contains("✔ Benchmarking complete, generated 2 benchmark(s)"));
    assert!(text.contains("…   console : printed to console"));
    assert!(text.contains("…   json    : benchmarks.json"));
}

fn report_has_request_buckets(value: &serde_json::Value) -> bool {
    let req = &value["benchmarks"][0]["requests"];
    req.get("successful").is_some()
        && req.get("errored").is_some()
        && req.get("incomplete").is_some()
}
