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
use guidellm_tokenizer::{Tokenizer, TokenizerError};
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
    let scenario = build_run_scenario(&RunSpec {
        backend: Some(format!(
            "kind=openai_http,target={base},model=mock,validate_backend=false"
        )),
        profile: Some(profile.into()),
        data: vec!["kind=synthetic_text,prompt_tokens=8,output_tokens=4".into()],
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
