//! Event-counted runs of the benchmark pipeline against the in-process mock server.
//!
//! These live in the integration-test crate, separate from `src/` unit tests.
//! Stops are request counts and injected HTTP failures. Time-based cases
//! (duration limits, over-saturation slopes, latency percentiles) are not here.

use std::sync::Arc;

use guidellm_backend::{Backend, OpenaiHttpBackend};
use guidellm_benchmark::{benchmark_with_deps, BenchmarkDeps, ConsoleOptions};
use guidellm_config::{build_run_scenario, BackendArgs, RunSpec};
use guidellm_mock_server::{serve_listener, MockServerConfig};
use guidellm_report::GenerativeBenchmarksReport;
use guidellm_schemas::GenerativeRequestStats;
use guidellm_tokenizer::{Tokenizer, TokenizerError};
use std::collections::HashMap;
use tokio::net::TcpListener;

struct WordTokenizer;

impl Tokenizer for WordTokenizer {
    fn model(&self) -> &str {
        "words"
    }
    fn encode_len(&self, text: &str) -> Result<usize, TokenizerError> {
        Ok(text.split_whitespace().count().max(1))
    }
    fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        Ok((0..self.encode_len(text)? as u32).collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        Ok(ids
            .iter()
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" "))
    }
    fn trim_to_token_count(
        &self,
        text: &str,
        target_tokens: usize,
    ) -> Result<String, TokenizerError> {
        let words: Vec<_> = text.split_whitespace().take(target_tokens.max(1)).collect();
        Ok(words.join(" "))
    }
    fn make_text_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<String, TokenizerError> {
        let mut text = format!("{unique}{fill}");
        while self.encode_len(&text)? < target_tokens.max(1) {
            text.push(' ');
            text.push_str(fill);
        }
        self.trim_to_token_count(&text, target_tokens.max(1))
    }
}

fn fast_config(fail_after_requests: Option<u64>) -> MockServerConfig {
    MockServerConfig {
        model: "mock".into(),
        ttft_ms: 0.0,
        ttft_ms_std: 0.0,
        itl_ms: 0.0,
        itl_ms_std: 0.0,
        output_tokens: 8,
        output_tokens_std: 0.0,
        fail_after_requests,
        ..MockServerConfig::default()
    }
}

/// Bind first so the port is accepting before the benchmark connects.
async fn spawn_server(config: MockServerConfig) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        serve_listener(config, listener)
            .await
            .expect("mock server stopped");
    });
    format!("http://{addr}")
}

async fn run(
    base: &str,
    profile: &str,
    constraints: Vec<String>,
    overrides: Vec<(String, String)>,
) -> GenerativeBenchmarksReport {
    run_with_data(
        base,
        profile,
        "kind=synthetic_text,prompt_tokens=8,output_tokens=4",
        constraints,
        overrides,
    )
    .await
}

async fn run_with_data(
    base: &str,
    profile: &str,
    data: &str,
    constraints: Vec<String>,
    overrides: Vec<(String, String)>,
) -> GenerativeBenchmarksReport {
    let scenario = build_run_scenario(&RunSpec {
        backend: Some(format!(
            "kind=openai_http,target={base},model=mock,validate_backend=false"
        )),
        profile: Some(profile.into()),
        data: vec![data.into()],
        constraints,
        outputs: vec!["kind=console".into()],
        overrides,
        ..Default::default()
    })
    .unwrap();

    let BackendArgs::OpenaiHttp(args) = scenario.spec.backend.known.clone();
    let mut backend = OpenaiHttpBackend::new(args);
    backend.process_startup().await.unwrap();

    benchmark_with_deps(
        scenario,
        BenchmarkDeps {
            backend: Arc::new(backend),
            tokenizer: Arc::new(WordTokenizer),
            install_ctrl_c: false,
            console: ConsoleOptions {
                interactive: false,
                print_tables: false,
            },
        },
        None,
    )
    .await
    .unwrap()
}

/// Synchronous streaming run records an exact successful count and report buckets.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sync_max_requests_streams_completions() {
    let base = spawn_server(fast_config(None)).await;
    let report = run(
        &base,
        "kind=synchronous",
        vec!["kind=max_requests,count=4".into()],
        Vec::new(),
    )
    .await;

    assert_eq!(report.benchmarks.len(), 1);
    let bench = &report.benchmarks[0];
    assert_eq!(bench.requests.successful.len(), 4);
    assert!(bench.requests.errored.is_empty());
    assert!(bench.requests.incomplete.is_empty());
    for sample in &bench.requests.successful {
        assert!(sample.output_tokens.unwrap_or(0) > 0);
        assert!(sample.request_latency.is_some());
    }

    let value = serde_json::to_value(&report).unwrap();
    assert!(value["benchmarks"][0]["requests"]["successful"].is_array());
    assert_eq!(
        value["benchmarks"][0]["requests"]["successful"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
}

/// Two concurrent stream settings each stop on their own request count.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_strategies_stop_on_request_count() {
    let base = spawn_server(fast_config(None)).await;
    let report = run(
        &base,
        "kind=concurrent,streams=1",
        vec!["kind=max_requests,count=2".into()],
        vec![("profile.streams".into(), "1,2".into())],
    )
    .await;

    assert_eq!(report.benchmarks.len(), 2);
    for bench in &report.benchmarks {
        assert_eq!(bench.requests.successful.len(), 2);
        assert!(bench.requests.errored.is_empty());
        assert!(bench.requests.incomplete.is_empty());
    }
}

/// A concurrent run with more streams than the request budget still reports
/// exactly `max_requests` completions.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_high_streams_respects_request_budget() {
    let base = spawn_server(fast_config(None)).await;
    let report = run(
        &base,
        "kind=concurrent,streams=8",
        vec!["kind=max_requests,count=2".into()],
        Vec::new(),
    )
    .await;

    assert_eq!(report.benchmarks.len(), 1);
    let bench = &report.benchmarks[0];
    assert_eq!(bench.requests.successful.len(), 2);
    assert!(bench.requests.errored.is_empty());
    assert!(bench.requests.incomplete.is_empty());
}

/// HTTP 500s after a fixed number of accepts stop the run at max_errors.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_errors_stops_on_injected_failure() {
    let base = spawn_server(fast_config(Some(2))).await;
    let report = run(
        &base,
        "kind=synchronous",
        vec![
            "kind=max_errors,count=1".into(),
            "kind=max_requests,count=20".into(),
        ],
        Vec::new(),
    )
    .await;

    assert_eq!(report.benchmarks.len(), 1);
    let bench = &report.benchmarks[0];
    assert_eq!(bench.requests.successful.len(), 2);
    assert_eq!(bench.requests.errored.len(), 1);
    assert!(bench.requests.incomplete.is_empty());
}

/// A full error-rate window of injected failures stops before the request cap.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_error_rate_stops_on_injected_failures() {
    let base = spawn_server(fast_config(Some(2))).await;
    let report = run(
        &base,
        "kind=synchronous",
        vec![
            "kind=max_error_rate,rate=0.5,window=4".into(),
            "kind=max_requests,count=20".into(),
        ],
        Vec::new(),
    )
    .await;

    assert_eq!(report.benchmarks.len(), 1);
    let bench = &report.benchmarks[0];
    assert_eq!(bench.requests.successful.len(), 2);
    assert_eq!(bench.requests.errored.len(), 2);
    assert!(bench.requests.incomplete.is_empty());
}

/// Users profile: the dataset delay gaps the second turn of each conversation.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn users_profile_applies_dataset_delay_between_turns() {
    let base = spawn_server(fast_config(None)).await;
    let report = run_with_data(
        &base,
        "kind=users,users=2",
        "kind=synthetic_text,prompt_tokens=4,output_tokens=2,turns=2,delay=0.2",
        vec!["kind=max_requests,count=6".into()],
        Vec::new(),
    )
    .await;

    assert_eq!(report.benchmarks.len(), 1);
    let bench = &report.benchmarks[0];
    assert_eq!(bench.requests.successful.len(), 6);
    assert!(bench.requests.errored.is_empty());

    // Group successful samples by conversation; each has a 2-turn chain whose
    // second turn must wait out the 0.2s think time after the first response.
    let mut by_conversation: HashMap<String, Vec<&GenerativeRequestStats>> = HashMap::new();
    for sample in &bench.requests.successful {
        let key = sample
            .info
            .conversation_id
            .clone()
            .unwrap_or_else(|| sample.request_id.clone());
        by_conversation.entry(key).or_default().push(sample);
    }
    assert!(
        by_conversation.len() >= 2,
        "expected multiple conversations"
    );
    // The max_requests cap can truncate the sessions that were in flight when
    // it fired, so only complete two-turn conversations carry the gap check.
    let mut complete = 0;
    for samples in by_conversation.values() {
        assert!(
            samples.len() <= 2,
            "expected at most two turns per conversation, got {}",
            samples.len()
        );
        if samples.len() < 2 {
            continue;
        }
        complete += 1;
        let first_end = samples[0].info.timings.request_end;
        let second_start = samples[1].info.timings.resolve_start;
        let (first_end, second_start) = match (first_end, second_start) {
            (Some(a), Some(b)) => (a, b),
            _ => panic!("expected request_end and resolve_start timings"),
        };
        let gap = second_start - first_end;
        assert!(
            gap >= 0.18,
            "inter-turn gap {gap} is below the 0.2s dataset delay"
        );
    }
    assert!(
        complete >= 2,
        "expected at least two complete conversations"
    );

    // The strategy JSON carries the users count/ramp and no think-time fields.
    let value = serde_json::to_value(&report).unwrap();
    let strategy = &value["benchmarks"][0]["config"]["strategy"];
    assert_eq!(strategy["type_"], "users");
    assert_eq!(strategy["users"], 2);
    assert!(strategy.get("think_time").is_none());
    assert!(strategy.get("streams").is_none());
}

/// Users profile with single-turn data behaves like concurrent.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn users_profile_single_turn_data() {
    let base = spawn_server(fast_config(None)).await;
    let report = run_with_data(
        &base,
        "kind=users,users=2",
        "kind=synthetic_text,prompt_tokens=4,output_tokens=2",
        vec!["kind=max_requests,count=4".into()],
        Vec::new(),
    )
    .await;

    assert_eq!(report.benchmarks.len(), 1);
    let bench = &report.benchmarks[0];
    assert_eq!(bench.requests.successful.len(), 4);
    assert!(bench.requests.errored.is_empty());
}

/// A synchronous audio transcription run records input audio metrics and files.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audio_transcription_records_input_audio_metrics() {
    let base = spawn_server(fast_config(None)).await;
    let scenario = build_run_scenario(&RunSpec {
        backend: Some(format!(
            "kind=openai_http,target={base},model=mock,validate_backend=false,\
             request_format=/v1/audio/transcriptions,stream=false"
        )),
        profile: Some("kind=synchronous".into()),
        data: vec![
            r#"{"kind":"synthetic_audio","duration_seconds":1.0,"sample_rate":16000,"format":"wav"}"#
                .into(),
        ],
        constraints: vec!["kind=max_requests,count=1".into()],
        outputs: vec!["kind=console".into()],
        ..Default::default()
    })
    .unwrap();

    let BackendArgs::OpenaiHttp(args) = scenario.spec.backend.known.clone();
    let mut backend = OpenaiHttpBackend::new(args);
    backend.process_startup().await.unwrap();
    let report = benchmark_with_deps(
        scenario,
        BenchmarkDeps {
            backend: Arc::new(backend),
            tokenizer: Arc::new(WordTokenizer),
            install_ctrl_c: false,
            console: ConsoleOptions {
                interactive: false,
                print_tables: false,
            },
        },
        None,
    )
    .await
    .unwrap();

    assert_eq!(report.benchmarks.len(), 1);
    let bench = &report.benchmarks[0];
    assert_eq!(bench.requests.successful.len(), 1);
    assert!(bench.requests.errored.is_empty());
    let sample = &bench.requests.successful[0];
    assert_eq!(sample.output.as_deref(), Some("mock"));
    assert_eq!(sample.input_metrics.measured.audio_samples, Some(16000));
    assert!(sample.input_metrics.measured.audio_bytes.unwrap_or(0) > 0);

    let args: serde_json::Value =
        serde_json::from_str(sample.request_args.as_deref().expect("args")).expect("json");
    assert!(args["files"]["file"].is_array());
    assert_eq!(args["files"]["file"][2], "audio/wav");
    assert_eq!(args["body"]["model"], "mock");
}

/// `metrics.sample_size=0` exports every completed record without payloads
/// while aggregate metrics still count them all.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sample_size_zero_clears_payloads_but_keeps_counts() {
    let base = spawn_server(fast_config(None)).await;
    let report = run(
        &base,
        "kind=synchronous",
        vec!["kind=max_requests,count=4".into()],
        vec![("metrics.sample_size".into(), "0".into())],
    )
    .await;

    let bench = &report.benchmarks[0];
    assert_eq!(bench.requests.successful.len(), 4);
    for sample in &bench.requests.successful {
        assert!(sample.request_args.is_none());
        assert!(sample.output.is_none());
        assert!(sample.reasoning_output.is_none());
        assert!(sample.tool_calls.is_none());
        assert!(sample.output_media.is_none());
        assert!(!sample.request_id.is_empty());
    }
    assert_eq!(bench.metrics.request_totals.successful, 4);
}

/// Knee profile runs one concurrent strategy per explicit initial point.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn knee_profile_runs_initial_streams() {
    let base = spawn_server(fast_config(None)).await;
    let report = run(
        &base,
        r#"{"kind":"knee","initial_streams":[1,2,3,4,5]}"#,
        vec!["kind=max_requests,count=2".into()],
        Vec::new(),
    )
    .await;

    assert_eq!(report.benchmarks.len(), 5);
    for bench in &report.benchmarks {
        assert_eq!(bench.requests.successful.len(), 2);
    }
    assert_eq!(report.conclusions.len(), 1);
    assert_eq!(report.conclusions[0]["kind"], "knee_detection");
    assert_eq!(report.conclusions[0]["adaptive_plan"]["status"], "skipped");
}

/// Positive `metrics.sample_size` reservoir-samples the report array while
/// aggregate metrics still see every record.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn positive_sample_size_caps_report_arrays() {
    let base = spawn_server(fast_config(None)).await;
    let report = run(
        &base,
        "kind=synchronous",
        vec!["kind=max_requests,count=6".into()],
        vec![("metrics.sample_size".into(), "2".into())],
    )
    .await;

    let bench = &report.benchmarks[0];
    assert_eq!(bench.requests.successful.len(), 2);
    // Retained samples keep their payloads.
    for sample in &bench.requests.successful {
        assert!(sample.output.is_some() || sample.output_tokens.unwrap_or(0) > 0);
    }
    assert_eq!(bench.metrics.request_totals.successful, 6);
}
