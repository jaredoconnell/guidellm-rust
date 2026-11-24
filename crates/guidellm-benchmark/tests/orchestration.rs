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
