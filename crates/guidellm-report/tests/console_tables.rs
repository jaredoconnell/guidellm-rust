//! Console tables for Python/Rust side-by-side comparison.

use guidellm_config::{
    BackendArgs, BenchmarkArgs, BenchmarkScenario, DataArgs, Lenient, LenientList,
    OpenaiHttpBackendArgs, OutputArgs, ProfileArgs, SyntheticTextDataArgs, TokenizerArgs,
};
use guidellm_report::{
    print_console_report_to, BenchmarkConfig, GenerativeBenchmark, GenerativeBenchmarksReport,
};

fn sample_report() -> GenerativeBenchmarksReport {
    let mut report = GenerativeBenchmarksReport::new(BenchmarkScenario::from_spec(BenchmarkArgs {
        backend: Lenient::known(BackendArgs::OpenaiHttp(OpenaiHttpBackendArgs {
            target: "http://localhost:8000".into(),
            model: "test".into(),
            validate_backend: false,
            ..Default::default()
        })),
        profile: Lenient::known(ProfileArgs::Concurrent {
            streams: vec![1, 5],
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
        outputs: LenientList::known(vec![OutputArgs::Console]),
        data_column_mapper: None,
        data_loader: None,
        data_preprocessors: vec![],
        data_finalizer: None,
        metrics: Default::default(),
        seed: 42,
    }));

    report.benchmarks.push(GenerativeBenchmark {
        type_: "generative_benchmark".into(),
        config: BenchmarkConfig {
            id_: "bench".into(),
            run_id: "r1".into(),
            run_index: 0,
            strategy: serde_json::json!({"type_": "concurrent", "streams": 1, "rampup_duration": 0.0}),
            constraints: serde_json::json!({}),
            sample_size: None,
            warmup: Default::default(),
            cooldown: Default::default(),
            prefer_response_metrics: true,
            slo: None,
            confidence: Some(0.95),
            profile: serde_json::json!({"kind": "concurrent"}),
            requests: serde_json::json!({"data": []}),
            backend: serde_json::json!({"kind": "openai_http"}),
            environment: serde_json::json!({}),
            warnings: Vec::new(),
        },
        scheduler_state: Default::default(),
        scheduler_metrics: Default::default(),
        metrics: Default::default(),
        requests: Default::default(),
        start_time: 1_700_000_000.0,
        end_time: 1_700_000_003.0,
        duration: 2.8,
        warmup_duration: 0.0,
        cooldown_duration: 0.0,
        warnings: Vec::new(),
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
    let typed = guidellm_report::GenerativeBenchmarksReport::load_file(path, Some("json")).unwrap();
    assert_eq!(typed.benchmarks[0].type_, "generative_benchmark");
    assert_eq!(typed.config.spec.seed, 42);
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

/// Console tables label a users strategy as users@N, reading /strategy/users.
///
/// ## WRITTEN BY AI ##
#[test]
fn console_labels_users_strategy() {
    let mut report = sample_report();
    report.benchmarks[0].config.strategy = serde_json::json!({
        "type_": "users",
        "users": 8,
        "rampup_duration": 5.0,
    });
    let mut buf = Vec::new();
    print_console_report_to(&mut buf, &report).unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(
        text.contains("users@8"),
        "no users@8 label in console output"
    );
    assert!(!text.contains("concurrent@1"));
}

/// Prefix-cache, goodput, and per-objective SLO columns render when present.
///
/// ## WRITTEN BY AI ##
#[test]
fn console_shows_cache_and_slo_tables() {
    let report = serde_json::json!({
        "benchmarks": [{
            "type_": "generative_benchmark",
            "config": {
                "strategy": {"type_": "concurrent", "streams": 1},
                "slo": {"ttft_ms": 200.0, "tpot_ms": 100.0}
            },
            "metrics": {
                "request_totals": {"successful": 1, "incomplete": 0, "errored": 0, "total": 1},
                "prompt_token_count": {
                    "successful": {"mean": 8.0, "median": 8.0, "count": 1, "total_sum": 8.0,
                        "percentiles": {"p95": 8.0}}
                },
                "output_token_count": {
                    "successful": {"mean": 4.0, "median": 4.0, "count": 1, "total_sum": 4.0,
                        "percentiles": {"p95": 4.0}}
                },
                "total_token_count": {
                    "successful": {"mean": 12.0, "median": 12.0, "count": 1, "total_sum": 12.0,
                        "percentiles": {"p95": 12.0}}
                },
                "prefix_cache_hit_rate": {
                    "successful": {"mean": 0.5, "median": 0.5, "count": 1, "total_sum": 0.5,
                        "percentiles": {"p95": 0.5}}
                },
                "slo_attainment": 0.75,
                "request_goodput": {"total": {"mean": 1.5, "count": 2}},
                "output_token_goodput": {"successful": {"mean": 3.0, "count": 4}},
                "slo_attainment_by_metric": {
                    "ttft_ms": {"conforming_requests": 3, "determined_requests": 4, "attainment": 0.75},
                    "tpot_ms": {"conforming_requests": 1, "determined_requests": 2, "attainment": 0.5}
                }
            }
        }]
    });
    let mut buf = Vec::new();
    guidellm_report::print_console_from_json_value_to(&mut buf, &report).unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(text.contains("Prefix Cache"));
    assert!(text.contains("Hit Rate"));
    assert!(text.contains("Per-Objective SLO Attainment"));
    assert!(text.contains("Goodput"));
    assert!(text.contains("TTFT"));
    assert!(text.contains("TPOT"));
    assert!(text.contains("ms/token"));
}

/// Knee conclusions print Python's status block after the tables.
///
/// ## WRITTEN BY AI ##
#[test]
fn console_prints_knee_conclusion() {
    let mut report = sample_report();
    report.conclusions.push(serde_json::json!({
        "kind": "knee_detection",
        "final": {
            "throughput": {
                "status": "ok",
                "knee": 1268.6819,
                "saturation_concurrency": 3000.0,
            }
        },
        "adaptive_plan": {
            "status": "ready",
            "concurrencies": [1116, 1119, 1122],
        }
    }));
    let mut buf = Vec::new();
    print_console_report_to(&mut buf, &report).unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(
        text.contains("✔ Throughput knee: 1268.68 concurrent streams"),
        "missing knee title in {text}"
    );
    assert!(
        text.contains("  First measured point at/above knee: 3000 concurrent streams"),
        "missing saturation detail in {text}"
    );
    assert!(
        text.contains("  Adaptive points selected: 1116, 1119, 1122"),
        "missing adaptive plan in {text}"
    );
    let throughput = text
        .find("Server Throughput Statistics (All Requests)")
        .expect("throughput table");
    let knee = text.find("Throughput knee:").expect("knee block");
    assert!(throughput < knee, "knee block must follow the tables");
}

/// A missing knee and skipped refinement render Python's info block.
///
/// ## WRITTEN BY AI ##
#[test]
fn console_prints_missing_knee_conclusion() {
    let mut report = sample_report();
    report.conclusions.push(serde_json::json!({
        "kind": "knee_detection",
        "final": {
            "throughput": {
                "status": "no_knee",
                "reason": "The throughput curve is approximately linear",
            }
        },
        "adaptive_plan": {
            "status": "skipped",
            "reason": "Adaptive refinement is disabled",
            "concurrencies": [],
        }
    }));
    let mut buf = Vec::new();
    print_console_report_to(&mut buf, &report).unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(
        text.contains("ℹ Throughput knee: not detected"),
        "missing info title in {text}"
    );
    assert!(
        text.contains("  Reason: The throughput curve is approximately linear"),
        "missing reason detail in {text}"
    );
    assert!(
        text.contains("  Adaptive refinement skipped: Adaptive refinement is disabled"),
        "missing skipped plan in {text}"
    );
}

/// Warnings print after the tables, grouped by strategy, with the note beneath.
///
/// ## WRITTEN BY AI ##
#[test]
fn console_prints_warnings_after_tables() {
    let mut report = sample_report();
    report.benchmarks[0].warnings = vec![guidellm_schemas::BenchmarkWarning {
        code: "slow".into(),
        message: "mean generation delay was 1.000s".into(),
        observed: 1.0,
        operator: guidellm_schemas::WarningOperator::Gt,
        target: 0.5,
        unit: guidellm_schemas::WarningUnit::Seconds,
        sample_count: 1,
        note: "note line".into(),
    }];
    let mut buf = Vec::new();
    print_console_report_to(&mut buf, &report).unwrap();
    let text = String::from_utf8(buf).unwrap();
    let table = text
        .find("Server Throughput Statistics (All Requests)")
        .unwrap_or_else(|| panic!("missing throughput table in {text}"));
    let warnings = text
        .find("Warnings (concurrent@1)")
        .unwrap_or_else(|| panic!("missing warnings group in {text}"));
    assert!(warnings > table, "warnings printed before tables:\n{text}");
    assert!(text.contains("⚠ mean generation delay was 1.000s"));
    assert!(text.contains("  note line"));
}
