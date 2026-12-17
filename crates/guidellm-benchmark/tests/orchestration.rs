//! Orchestration with a scripted backend and word tokenizer.

use std::sync::Arc;

use guidellm_backend::ScriptedBackend;
use guidellm_benchmark::{benchmark_with_deps, BenchmarkDeps};
use guidellm_config::{build_run_scenario, RunSpec};
use guidellm_tokenizer::{Tokenizer, TokenizerError};

struct WordTokenizer;

impl Tokenizer for WordTokenizer {
    fn model(&self) -> &str {
        "words"
    }
    fn encode_len(&self, text: &str) -> Result<usize, TokenizerError> {
        Ok(text.split_whitespace().count())
    }
    fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        Ok((0..self.encode_len(text)? as u32).collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        Ok(ids.iter().map(|_| "w").collect::<Vec<_>>().join(" "))
    }
    fn trim_to_token_count(
        &self,
        text: &str,
        target_tokens: usize,
    ) -> Result<String, TokenizerError> {
        let words: Vec<_> = text.split_whitespace().take(target_tokens).collect();
        if words.len() < target_tokens {
            return Err(TokenizerError::Tokenizer("short".into()));
        }
        Ok(words.join(" "))
    }
    fn make_text_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<String, TokenizerError> {
        let mut text = format!("{unique}{fill}");
        while self.encode_len(&text)? < target_tokens {
            text.push(' ');
            text.push_str(fill);
        }
        self.trim_to_token_count(&text, target_tokens)
    }
}

/// stopping_scope=all skips later concurrent strategies.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constraint_all_skips_second_strategy() {
    let scenario = build_run_scenario(&RunSpec {
        backend: Some(
            "kind=openai_http,target=http://127.0.0.1:9,validate_backend=false,model=m".into(),
        ),
        profile: Some("kind=concurrent,streams=1".into()),
        data: vec!["kind=synthetic_text,prompt_tokens=4,output_tokens=2".into()],
        constraints: vec!["kind=max_requests,count=2,stopping_scope=all".into()],
        outputs: vec!["kind=console".into()],
        overrides: vec![("profile.streams".into(), "1,5".into())],
        ..Default::default()
    })
    .unwrap();

    let report = benchmark_with_deps(
        scenario,
        BenchmarkDeps {
            backend: Arc::new(ScriptedBackend::default()),
            tokenizer: Arc::new(WordTokenizer),
            install_ctrl_c: false,
            console: guidellm_benchmark::ConsoleOptions::default(),
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(report.benchmarks.len(), 1);
    assert_eq!(report.benchmarks[0].requests.successful.len(), 2);
    assert!(report.benchmarks[0].requests.errored.is_empty());
}

/// stopping_scope=all also escalates across a users profile sweep.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn users_constraint_all_skips_second_strategy() {
    let scenario = build_run_scenario(&RunSpec {
        backend: Some(
            "kind=openai_http,target=http://127.0.0.1:9,validate_backend=false,model=m".into(),
        ),
        profile: Some("kind=users,users=1".into()),
        data: vec!["kind=synthetic_text,prompt_tokens=4,output_tokens=2".into()],
        constraints: vec!["kind=max_requests,count=2,stopping_scope=all".into()],
        outputs: vec!["kind=console".into()],
        overrides: vec![("profile.users".into(), "1,2".into())],
        ..Default::default()
    })
    .unwrap();

    let report = benchmark_with_deps(
        scenario,
        BenchmarkDeps {
            backend: Arc::new(ScriptedBackend::default()),
            tokenizer: Arc::new(WordTokenizer),
            install_ctrl_c: false,
            console: guidellm_benchmark::ConsoleOptions::default(),
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(report.benchmarks.len(), 1);
    assert_eq!(report.benchmarks[0].requests.successful.len(), 2);
    assert!(report.benchmarks[0].requests.errored.is_empty());
}

/// Configured warning rules run against the compiled metrics after a strategy.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warning_rules_run_against_compiled_metrics() {
    let metrics = r#"{"kind":"generative","warnings":[{"code":"always","metric":{"name":"request_totals.total"},"target":0,"note":"fired"}]}"#;
    let scenario = build_run_scenario(&RunSpec {
        backend: Some(
            "kind=openai_http,target=http://127.0.0.1:9,validate_backend=false,model=m".into(),
        ),
        profile: Some("kind=synchronous".into()),
        data: vec!["kind=synthetic_text,prompt_tokens=4,output_tokens=2".into()],
        constraints: vec!["kind=max_requests,count=2".into()],
        outputs: vec!["kind=console".into()],
        metrics: Some(metrics.into()),
        ..Default::default()
    })
    .unwrap();

    let report = benchmark_with_deps(
        scenario,
        BenchmarkDeps {
            backend: Arc::new(ScriptedBackend::default()),
            tokenizer: Arc::new(WordTokenizer),
            install_ctrl_c: false,
            console: guidellm_benchmark::ConsoleOptions::default(),
        },
        None,
    )
    .await
    .unwrap();

    let benchmark = &report.benchmarks[0];
    assert_eq!(benchmark.warnings.len(), 1, "{:?}", benchmark.warnings);
    assert_eq!(benchmark.warnings[0].code, "always");
    assert_eq!(benchmark.warnings[0].note, "fired");
    assert_eq!(
        benchmark.warnings[0].message,
        "request totals.total was 2 (target 0)."
    );
    assert_eq!(benchmark.scheduler_metrics.strategy_type, "synchronous");
}

/// dataset_incomplete is false when a finite sample cap is consumed and true
/// when a constraint stops before the iterator ends.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dataset_incomplete_tracks_natural_exhaustion() {
    async fn run(
        scenario: guidellm_config::BenchmarkScenario,
    ) -> guidellm_report::GenerativeBenchmarksReport {
        benchmark_with_deps(
            scenario,
            BenchmarkDeps {
                backend: Arc::new(ScriptedBackend::default()),
                tokenizer: Arc::new(WordTokenizer),
                install_ctrl_c: false,
                console: guidellm_benchmark::ConsoleOptions::default(),
            },
            None,
        )
        .await
        .unwrap()
    }

    let base = |data_loader: Option<&str>| RunSpec {
        backend: Some(
            "kind=openai_http,target=http://127.0.0.1:9,validate_backend=false,model=m".into(),
        ),
        profile: Some("kind=synchronous".into()),
        data: vec!["kind=synthetic_text,prompt_tokens=4,output_tokens=2".into()],
        constraints: vec!["kind=max_requests,count=2".into()],
        data_loader: data_loader.map(str::to_string),
        outputs: vec!["kind=console".into()],
        ..Default::default()
    };

    let complete = run(build_run_scenario(&base(Some("kind=pytorch,samples=2"))).unwrap()).await;
    assert!(!complete.benchmarks[0].scheduler_metrics.dataset_incomplete);

    let incomplete = run(build_run_scenario(&base(None)).unwrap()).await;
    assert!(
        incomplete.benchmarks[0]
            .scheduler_metrics
            .dataset_incomplete
    );
}

/// A dataset source that fails after the run starts must fail the benchmark
/// with the loader error instead of reporting a completed run.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dataset_error_after_prefetch_fails_the_run() {
    let path =
        std::env::temp_dir().join(format!("guidellm-short-samples-{}.csv", std::process::id()));
    std::fs::write(&path, "prompt\na\nb\n").unwrap();
    let scenario = build_run_scenario(&RunSpec {
        backend: Some(
            "kind=openai_http,target=http://127.0.0.1:9,validate_backend=false,model=m".into(),
        ),
        // Start streaming immediately so the producer error lands mid-run.
        profile: Some("kind=synchronous,prefetch=0".into()),
        data: vec![format!("kind=csv_file,path={}", path.display())],
        constraints: vec!["kind=max_duration,seconds=5".into()],
        data_loader: Some("kind=pytorch,samples=5".into()),
        outputs: vec!["kind=console".into()],
        ..Default::default()
    })
    .unwrap();

    let error = benchmark_with_deps(
        scenario,
        BenchmarkDeps {
            backend: Arc::new(ScriptedBackend::default()),
            tokenizer: Arc::new(WordTokenizer),
            install_ctrl_c: false,
            console: guidellm_benchmark::ConsoleOptions::default(),
        },
        None,
    )
    .await
    .expect_err("a dataset shortfall must fail the run");
    let message = error.to_string();
    assert!(
        message.contains("requested 5 samples"),
        "expected the loader error, got: {message}"
    );
    let _ = std::fs::remove_file(path);
}
