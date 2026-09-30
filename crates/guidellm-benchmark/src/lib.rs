//! Benchmark orchestration for GuideLLM Rust.

mod progress;

use std::sync::Arc;
use std::time::Duration;

use guidellm_backend::{Backend, OpenaiHttpBackend};
use guidellm_config::{BackendArgs, BenchmarkScenario, DataArgs, TokenizerArgs};
use guidellm_data::SyntheticTextGenerator;
use guidellm_report::{
    load_report_for_export, write_outputs, GenerativeBenchmark, GenerativeBenchmarksReport,
};
use guidellm_scheduler::{Scheduler, StrategyConfig, StrategyStopReason};
use guidellm_schemas::MetricsAccumulator;
use guidellm_tokenizer::{HfTokenizer, Tokenizer};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use uuid::Uuid;

use crate::progress::consume_with_progress;

/// How often to emit live progress lines during a strategy.
const STATUS_LOG_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Debug, Error)]
pub enum BenchmarkError {
    #[error("{0}")]
    Message(String),
    #[error(transparent)]
    Tokenizer(#[from] guidellm_tokenizer::TokenizerError),
    #[error(transparent)]
    Data(#[from] guidellm_data::DataError),
    #[error(transparent)]
    Backend(#[from] guidellm_backend::BackendError),
    #[error(transparent)]
    Report(#[from] guidellm_report::ReportError),
}

/// Injected runtime dependencies so orchestration can run without HTTP or the hub.
pub struct BenchmarkDeps {
    pub backend: Arc<dyn Backend>,
    pub tokenizer: Arc<dyn Tokenizer>,
    /// Production installs a ctrl-c handler. Tests leave this false.
    pub install_ctrl_c: bool,
}

pub async fn benchmark_generative_text(
    scenario: BenchmarkScenario,
) -> Result<GenerativeBenchmarksReport, BenchmarkError> {
    scenario.spec.validate().map_err(BenchmarkError::Message)?;

    let mut backend_args = match &scenario.spec.backend {
        BackendArgs::OpenaiHttp(a) => a.clone(),
    };

    info!(
        target = %backend_args.target,
        request_format = %backend_args.request_format,
        validate_backend = backend_args.validate_backend,
        "initializing backend"
    );

    let mut backend = OpenaiHttpBackend::new(backend_args.clone());
    backend.process_startup().await?;
    if let Err(e) = backend.validate().await {
        warn!(error = %e, "backend validation failed");
        return Err(e.into());
    }

    // Resolve model: CLI tokenizer/backend, else discover from /v1/models.
    let mut tokenizer_model = match &scenario.spec.tokenizer {
        TokenizerArgs::HuggingfaceAuto { model } => model.clone(),
    };
    if tokenizer_model.is_empty() {
        tokenizer_model = backend_args.model.clone();
    }
    if tokenizer_model.is_empty() {
        if let Some(discovered) = backend.discover_model().await? {
            info!(model = %discovered, "discovered model from /v1/models");
            tokenizer_model = discovered;
        }
    }
    if tokenizer_model.is_empty() {
        return Err(BenchmarkError::Message(
            "model is required on --backend/--tokenizer or discoverable via /v1/models".into(),
        ));
    }
    if backend_args.model.is_empty() {
        backend_args.model = tokenizer_model.clone();
        // Rebuild backend with resolved model for request bodies.
        let mut rebuilt = OpenaiHttpBackend::new(backend_args.clone());
        rebuilt.process_startup().await?;
        backend = rebuilt;
    }

    let tokenizer =
        Arc::new(HfTokenizer::from_pretrained(&tokenizer_model).await?) as Arc<dyn Tokenizer>;
    info!(model = %tokenizer.model(), "tokenizer ready");
    let backend: Arc<dyn Backend> = Arc::new(backend);

    benchmark_with_deps(
        scenario,
        BenchmarkDeps {
            backend,
            tokenizer,
            install_ctrl_c: true,
        },
    )
    .await
}

pub async fn benchmark_with_deps(
    scenario: BenchmarkScenario,
    deps: BenchmarkDeps,
) -> Result<GenerativeBenchmarksReport, BenchmarkError> {
    scenario.spec.validate().map_err(BenchmarkError::Message)?;

    let backend = deps.backend;
    let tokenizer = deps.tokenizer;
    info!(model = %tokenizer.model(), "tokenizer ready");

    let run_id = Uuid::new_v4().to_string();
    let mut report = GenerativeBenchmarksReport::new(scenario.clone());

    let streams = scenario.spec.profile.streams_list();
    let parent_cancel = CancellationToken::new();

    info!(
        run_id = %run_id,
        strategies = streams.len(),
        constraints = scenario.spec.constraints.len(),
        "starting benchmark run"
    );

    if deps.install_ctrl_c {
        let cancel = parent_cancel.clone();
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            warn!("ctrl-c received; cancelling in-flight requests");
            cancel.cancel();
        });
    }

    for (strategy_index, &_streams) in streams.iter().enumerate() {
        let strategy = StrategyConfig::from_profile(&scenario.spec.profile, strategy_index);
        let strategy_label = match &scenario.spec.profile {
            guidellm_config::ProfileArgs::Synchronous { .. } => "synchronous".to_string(),
            guidellm_config::ProfileArgs::Concurrent { .. } => {
                format!("concurrent@{}", strategy.streams)
            }
        };

        info!(
            strategy = %strategy_label,
            strategy_index,
            streams = strategy.streams,
            warmup = ?strategy.warmup,
            cooldown = ?strategy.cooldown,
            status_interval_s = STATUS_LOG_INTERVAL.as_secs(),
            "starting strategy"
        );

        if let Some(warmup) = strategy.warmup {
            info!(warmup, "warmup sleep");
            tokio::time::sleep(std::time::Duration::from_secs_f64(warmup)).await;
        }

        let data = scenario
            .spec
            .data
            .first()
            .ok_or_else(|| BenchmarkError::Message("no data configured".into()))?;
        let mut generator =
            SyntheticTextGenerator::from_data_args(data, tokenizer.clone(), scenario.spec.seed)?;

        let (tx, rx) = mpsc::unbounded_channel();
        let accumulator = MetricsAccumulator::new(scenario.spec.metrics.prefer_response_metrics)
            .with_sample_size(scenario.spec.metrics.sample_size);

        let scheduler = Scheduler::new(
            Arc::clone(&backend),
            &scenario.spec.constraints,
            &strategy,
            parent_cancel.child_token(),
        );

        let label = strategy_label.clone();
        let streams_n = strategy.streams;
        let consumer = tokio::spawn(async move {
            consume_with_progress(
                rx,
                accumulator,
                label,
                strategy_index,
                streams_n,
                STATUS_LOG_INTERVAL,
            )
            .await
        });

        // Infinite synthetic supply until constraints stop the run.
        // Tokenizer encode loops are CPU-heavy; block_in_place keeps the
        // multi-threaded runtime responsive for HTTP streams.
        let next_graph = move || tokio::task::block_in_place(|| generator.next_graph().ok());
        let stop_reason = scheduler.run(next_graph, tx).await;

        let strategy_metrics = consumer
            .await
            .map_err(|e| BenchmarkError::Message(e.to_string()))?;
        let metrics = strategy_metrics.metrics;

        if let Some(cooldown) = strategy.cooldown {
            info!(cooldown, "cooldown sleep");
            tokio::time::sleep(std::time::Duration::from_secs_f64(cooldown)).await;
        }

        info!(
            strategy = %strategy_label,
            strategy_index,
            requests = metrics.total.request_count,
            completed = metrics.successful.request_count,
            incomplete = metrics.incomplete.request_count,
            errored = metrics.errored.request_count,
            req_per_s = format!("{:.2}", metrics.requests_per_second),
            out_tok_per_s = format!("{:.1}", metrics.output_tokens_per_second),
            in_tok_per_s = format!("{:.1}", metrics.input_tokens_per_second),
            duration_s = format!("{:.1}", metrics.duration_seconds),
            ?stop_reason,
            "strategy complete"
        );

        report.benchmarks.push(GenerativeBenchmark {
            run_id: run_id.clone(),
            run_index: strategy_index,
            strategy: serde_json::json!({
                "kind": match &scenario.spec.profile {
                    guidellm_config::ProfileArgs::Synchronous { .. } => "synchronous",
                    guidellm_config::ProfileArgs::Concurrent { .. } => "concurrent",
                },
                "streams": strategy.streams,
            }),
            start_time: strategy_metrics.start_time,
            end_time: strategy_metrics.end_time,
            duration: Some(metrics.duration_seconds),
            warmup_duration: strategy.warmup.or(Some(0.0)),
            cooldown_duration: strategy.cooldown.or(Some(0.0)),
            metrics,
            requests: strategy_metrics.requests,
        });

        if parent_cancel.is_cancelled() || stop_reason == StrategyStopReason::Cancelled {
            break;
        }
        if stop_reason == StrategyStopReason::ConstraintAll {
            info!(
                strategy = %strategy_label,
                "constraint stopping_scope=all; skipping remaining strategies"
            );
            break;
        }
    }

    info!(
        strategies_completed = report.benchmarks.len(),
        "benchmark run finished; writing outputs"
    );

    let paths = write_outputs(&report, &scenario.spec.outputs)?;
    for p in &paths {
        info!(path = %p.display(), "wrote report");
    }

    Ok(report)
}

pub async fn export_report(
    path: &std::path::Path,
    outputs: &[guidellm_config::OutputArgs],
) -> Result<(), BenchmarkError> {
    let report = load_report_for_export(path)?;
    let paths = report.write_outputs(outputs)?;
    for p in paths {
        info!(path = %p.display(), "exported report");
    }
    Ok(())
}

/// Ensure DataArgs reference is used (avoid unused import warnings in some cfgs).
pub fn _data_kind(data: &DataArgs) -> &'static str {
    match data {
        DataArgs::SyntheticText(_) => "synthetic_text",
    }
}
