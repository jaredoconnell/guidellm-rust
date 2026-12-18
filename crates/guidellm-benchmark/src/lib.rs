//! Benchmark orchestration for GuideLLM Rust.

mod knee;
mod live;
mod prefetch;
mod profiles;
mod progress;
mod trace_warnings;
mod warnings;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use guidellm_backend::{Backend, OpenaiHttpBackend};
use guidellm_config::{BackendArgs, BenchmarkScenario, DataArgs, TokenizerArgs};
use guidellm_data::{open_graph_source, FeedControl, GraphFeed, LoadStatus};
use guidellm_report::{
    load_report_for_export, write_outputs, GenerativeBenchmark, GenerativeBenchmarksReport,
};
use guidellm_scheduler::{
    ArrivalPlan, Scheduler, SchedulerError, StrategyConfig, StrategyStopReason,
};
use guidellm_schemas::{CompiledWindow, MetricsAccumulator};
use guidellm_tokenizer::{HfTokenizer, Tokenizer};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use uuid::Uuid;

use crate::live::LiveConsole;
use crate::prefetch::{
    prefetch_horizon, prefetch_progress_target, reject_full_prefetch, resolve_min_prefetch,
    resolve_profile_prefetch, trim_offsets,
};
use crate::progress::{consume_with_progress, LiveTick};
use crate::trace_warnings::trace_replay_warnings;

pub use crate::live::{AboveBarsWriter, LiveConsole as InteractiveConsole};
pub use crate::warnings::BenchmarkWarningAnalyzer;

impl LoadStatus for LiveConsole {
    fn set_message(&mut self, message: &str) {
        self.set_overall_message(message);
    }
}

/// Whether `run` draws the live console and the final tables.
#[derive(Debug, Clone)]
pub struct ConsoleOptions {
    /// Draw in-place bars when stderr is a terminal.
    pub interactive: bool,
    /// Print the finalize summary tables.
    pub print_tables: bool,
}

impl Default for ConsoleOptions {
    fn default() -> Self {
        Self {
            interactive: false,
            print_tables: true,
        }
    }
}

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
    pub console: ConsoleOptions,
}

/// Run a full benchmark scenario against a real HTTP backend: builds the
/// `OpenaiHttpBackend` and tokenizer (resolving the model via `/v1/models` if
/// not configured), then delegates to [`benchmark_with_deps`]. This is the
/// entrypoint used by the `guidellm run` CLI command.
pub async fn benchmark_generative_text(
    scenario: BenchmarkScenario,
    console: ConsoleOptions,
    mut live: Option<&mut LiveConsole>,
) -> Result<GenerativeBenchmarksReport, BenchmarkError> {
    scenario.spec.validate().map_err(BenchmarkError::Message)?;

    let mut backend_args = match &*scenario.spec.backend {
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
    let mut tokenizer_model = match &*scenario.spec.tokenizer {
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

    if let Some(ui) = live.as_mut() {
        ui.set_overall_message("Loading tokenizer");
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
            console,
        },
        live,
    )
    .await
}

/// Core orchestration loop, parameterized over injected [`BenchmarkDeps`] so
/// tests can substitute a mock backend/tokenizer. Loads the dataset once
/// (shared across strategies when finite), then runs each strategy the
/// profile driver produces in turn, accumulating metrics and appending a
/// [`GenerativeBenchmark`] to the report per strategy.
pub async fn benchmark_with_deps(
    scenario: BenchmarkScenario,
    deps: BenchmarkDeps,
    live: Option<&mut LiveConsole>,
) -> Result<GenerativeBenchmarksReport, BenchmarkError> {
    scenario.spec.validate().map_err(BenchmarkError::Message)?;

    let backend = deps.backend;
    let tokenizer = deps.tokenizer;

    let run_id = Uuid::new_v4().to_string();
    let mut report = GenerativeBenchmarksReport::new(scenario.clone());

    let planned = scenario.spec.profile.planned_strategy_count();
    let parent_cancel = CancellationToken::new();
    // Filled once the finite dataset feed exists. Ctrl-C stops it so a cursor
    // blocked on the next conversation wakes up.
    let feed_stop: Arc<Mutex<Option<FeedControl>>> = Arc::new(Mutex::new(None));
    let mut driver = profiles::ProfileDriver::new(&scenario.spec.profile, scenario.spec.seed);

    info!(
        run_id = %run_id,
        strategies = planned,
        constraints = scenario.spec.constraints.len(),
        "starting benchmark run"
    );

    let mut owned_live =
        if live.is_none() && deps.console.interactive && crate::live::stderr_is_terminal() {
            Some(LiveConsole::start(true))
        } else {
            None
        };
    let mut live = match live {
        Some(ui) => Some(ui),
        None => owned_live.as_mut(),
    };

    if deps.install_ctrl_c {
        let cancel = parent_cancel.clone();
        let feed_stop = Arc::clone(&feed_stop);
        tokio::spawn(async move {
            // tokio's handler consumes SIGINT, so a second press would otherwise
            // do nothing while a tokenization is still inside `next_graph`.
            let mut presses = 0u8;
            loop {
                if tokio::signal::ctrl_c().await.is_err() {
                    break;
                }
                presses += 1;
                if presses == 1 {
                    warn!("ctrl-c received; cancelling in-flight requests");
                    cancel.cancel();
                    if let Ok(slot) = feed_stop.lock() {
                        if let Some(stop) = slot.as_ref() {
                            stop.stop();
                        }
                    }
                } else {
                    warn!("ctrl-c received again; exiting");
                    crate::live::show_terminal_cursor();
                    std::process::exit(130);
                }
            }
        });
    }

    if let Some(ui) = live.as_mut() {
        // Python pre-creates one row per strategy: finished rows stay, later ones wait.
        for index in 0..planned {
            let label = strategy_label(&scenario.spec.profile, index, scenario.spec.seed);
            ui.add_strategy(&label);
        }
    }

    // One producer fills a shared cache. Each strategy waits for its own
    // resolved prefetch count, then reads the cache from the start.
    let data = scenario
        .spec
        .data
        .first()
        .ok_or_else(|| BenchmarkError::Message("no data configured".into()))?;
    let data_kind = _data_kind(data);
    if let Some(ui) = live.as_mut() {
        ui.set_overall_message("Loading dataset");
    }
    info!(
        data_kind,
        min_prefetch = ?scenario.spec.min_prefetch(),
        prefetch_factor = scenario.spec.prefetch_factor(),
        "loading dataset"
    );
    let load_started = Instant::now();
    let mut load_status: Option<&mut dyn LoadStatus> = None;
    if let Some(ui) = live.as_deref_mut() {
        load_status = Some(ui as &mut dyn LoadStatus);
    }
    let pooling = matches!(
        scenario.spec.data_column_mapper.as_deref(),
        Some(guidellm_config::DataColumnMapperArgs::PoolingColumnMapper)
    );
    let opened = open_graph_source(
        &scenario.spec.data,
        scenario.spec.data_column_mapper.as_deref(),
        scenario.spec.data_loader.as_deref(),
        Arc::clone(&tokenizer),
        scenario.spec.seed,
        pooling,
        &mut load_status,
    )
    .await
    .map_err(|e| BenchmarkError::Message(e.to_string()))?;
    let single_trace = scenario.spec.data.len() == 1 && data.is_trace();
    let sample_cap = {
        let samples = scenario.spec.data_samples();
        (samples > 0).then_some(samples as usize)
    };
    let replay_offsets = trim_offsets(&opened.start_offsets, sample_cap).to_vec();
    let indefinite = opened.indefinite;
    let feed = GraphFeed::spawn(
        0,
        scenario.spec.prefetch_factor(),
        opened.cycle,
        opened.source,
        opened.in_progress,
    );
    if indefinite {
        feed.retain_prefetch_cap();
    }
    if let Ok(mut slot) = feed_stop.lock() {
        *slot = Some(feed.control());
    }
    let mut dataset_logged = false;

    let mut strategy_index = 0usize;
    // Per-strategy lifecycle: resolve prefetch, run the scheduler over the
    // shared feed, compile windowed metrics, then append one report entry.
    // `parent_cancel` stops every strategy; indefinite feeds keep their
    // prefetch cap so the producer cannot run unbounded between strategies.
    while !parent_cancel.is_cancelled() {
        let Some(strategy) = driver.next_strategy(strategy_index) else {
            break;
        };
        let strategy_label = strategy.label();

        info!(
            strategy = %strategy_label,
            strategy_index,
            streams = strategy.streams,
            warmup = ?strategy.warmup,
            cooldown = ?strategy.cooldown,
            status_interval_s = STATUS_LOG_INTERVAL.as_secs(),
            "starting strategy"
        );

        let (_, max_seconds) = finite_targets(&scenario.spec.constraints, strategy_index);
        let horizon = prefetch_horizon(max_seconds, strategy.replay_time_scale());
        let choice = resolve_profile_prefetch(
            scenario.spec.min_prefetch(),
            single_trace,
            &replay_offsets,
            horizon,
            request_prefetch_count(&scenario.spec.constraints, strategy_index),
        )
        .map_err(BenchmarkError::Message)?;
        reject_full_prefetch(choice.explicit, indefinite).map_err(BenchmarkError::Message)?;
        let resolved = resolve_min_prefetch(
            choice.explicit,
            strategy.requests_limit(),
            choice.trace_count,
        );
        let display_target = prefetch_progress_target(resolved, choice.schedule_length);
        if let Some(ui) = live.as_mut() {
            ui.set_overall_message(prefetch_status(resolved, display_target, feed.produced()));
        }
        feed.wait_for_with(resolved, |graphs| {
            if let Some(ui) = live.as_mut() {
                ui.set_overall_message(prefetch_status(resolved, display_target, graphs));
            }
        })
        .map_err(|e| BenchmarkError::Message(e.to_string()))?;
        // Ctrl-C during preload stops the feed with an empty cache. That is a
        // cancelled run, not a dataset that failed to produce requests.
        // A resolved count of 0 returns before the first graph is built, so an
        // empty queue there is streaming, not an empty dataset.
        if !parent_cancel.is_cancelled()
            && feed.produced() == 0
            && (resolved != 0 || feed.is_finished())
        {
            return Err(BenchmarkError::Message(
                "dataset produced no requests".into(),
            ));
        }
        if !dataset_logged {
            dataset_logged = true;
            info!(
                data_kind,
                graphs = feed.produced(),
                elapsed_s = load_started.elapsed().as_secs_f64(),
                "dataset ready"
            );
        }

        let mut finite = Some(feed.cursor());

        let (tx, rx) = mpsc::unbounded_channel();
        let accumulator = MetricsAccumulator::new(scenario.spec.metrics.prefer_response_metrics)
            .with_sample_size(scenario.spec.metrics.sample_size)
            .with_schedule(
                strategy.arrival.defines_arrival_schedule(),
                scenario.spec.metrics.confidence,
            );

        let scheduler = Scheduler::new(
            Arc::clone(&backend),
            &scenario.spec.constraints,
            &strategy,
            parent_cancel.child_token(),
        )
        .with_multiturn_reasoning(
            scenario
                .spec
                .backend
                .as_openai()
                .multiturn_reasoning
                .clone(),
        );

        let label = strategy_label.clone();
        let streams_n = strategy.streams;
        let (max_requests, _) = finite_targets(&scenario.spec.constraints, strategy_index);
        let status_interval = STATUS_LOG_INTERVAL;
        let live_tick = live.as_mut().and_then(|ui| {
            let strategy_bar = ui.bar(strategy_index)?;
            let tokens = ui.token_bar(strategy_index)?;
            Some(LiveTick {
                strategy: strategy_bar,
                tokens,
                overall: ui.overall(),
                strategy_index,
                strategy_count: planned,
                max_requests,
                max_seconds,
                start_hm: chrono::Local::now().format("%H:%M:%S").to_string(),
                label: strategy_label.clone(),
            })
        });
        let consumer = tokio::spawn(async move {
            consume_with_progress(
                rx,
                accumulator,
                label,
                strategy_index,
                streams_n,
                status_interval,
                live_tick,
            )
            .await
        });

        // Tokenizer encode loops and feed condvar waits are blocking;
        // block_in_place keeps the multi-threaded runtime responsive.
        let dataset_exhausted = Arc::new(AtomicBool::new(false));
        let exhaustion_flag = Arc::clone(&dataset_exhausted);
        let mut graphs_taken: usize = 0;
        let next_graph = {
            move || {
                tokio::task::block_in_place(|| match finite.as_mut() {
                    Some(sequence) => {
                        let graph = sequence
                            .next_graph()
                            .map_err(|err| SchedulerError::Data(err.to_string()))?;
                        match &graph {
                            Some(_) => {
                                graphs_taken += 1;
                                if sample_cap.is_some_and(|cap| graphs_taken >= cap) {
                                    exhaustion_flag.store(true, Ordering::SeqCst);
                                }
                            }
                            None => exhaustion_flag.store(true, Ordering::SeqCst),
                        }
                        Ok(graph)
                    }
                    None => Ok(None),
                })
            }
        };
        let run_start = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let stop_reason = match scheduler.run(next_graph, tx).await {
            Ok(reason) => reason,
            Err(error) => {
                // Drain the result channel before returning so the consumer
                // task exits with the scheduler.
                let _ = consumer.await;
                return Err(BenchmarkError::Message(format!(
                    "strategy '{strategy_label}' failed: {error}"
                )));
            }
        };
        let generation_delay = guidellm_schemas::PyDistribution::from_samples(
            &scheduler.take_generation_delays(),
            scenario.spec.metrics.confidence,
        );

        let strategy_metrics = consumer
            .await
            .map_err(|e| BenchmarkError::Message(e.to_string()))?;
        let window = guidellm_schemas::resolve_measurement_window(
            run_start,
            &strategy.warmup,
            &strategy.cooldown,
            max_requests,
            max_seconds,
            &strategy_metrics.accumulator.spans(),
        );
        let CompiledWindow {
            metrics,
            requests,
            metric_requests,
        } = strategy_metrics
            .accumulator
            .compile_window(&window, scenario.spec.metrics.slo.as_ref());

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

        let strategy_value = strategy_report_value(&strategy);
        let schedule = metrics
            .request_dispatch_delay
            .as_ref()
            .and_then(|dispatch| {
                Some(guidellm_schemas::ScheduleDists {
                    dispatch: dispatch.clone(),
                    scheduled: metrics.request_scheduled_latency.clone()?,
                    predecessor: metrics.turn_predecessor_delay.clone()?,
                    scheduling: metrics.turn_scheduling_delay.clone()?,
                })
            });
        let python_metrics =
            guidellm_schemas::compile_python_metrics(guidellm_schemas::PythonMetricSources {
                successful: &metric_requests.successful,
                incomplete: &metric_requests.incomplete,
                errored: &metric_requests.errored,
                measure_start: window.measure_start,
                measure_end: window.measure_end,
                confidence: scenario.spec.metrics.confidence,
                slo: scenario.spec.metrics.slo.as_ref(),
                defines_arrival_schedule: strategy.arrival.defines_arrival_schedule(),
                root_dispatch_delay: metrics.root_dispatch_delay.clone(),
                schedule,
            });
        let end_time = strategy_metrics.end_time.unwrap_or(window.request_end);
        // worker_loop_lag and runtime_scheduling_lag read the same samples, so
        // measure the distribution once and drain each buffer once.
        let scheduling_lag = guidellm_schemas::PyDistribution::from_samples(
            &scheduler.take_runtime_scheduling_lags(),
            scenario.spec.metrics.confidence,
        );
        let worker_busy_ratio = guidellm_schemas::PyDistribution::from_samples(
            &scheduler.take_runtime_worker_busy_ratios(),
            scenario.spec.metrics.confidence,
        );
        let global_queue_depth = guidellm_schemas::PyDistribution::from_samples(
            &scheduler.take_runtime_global_queue_depths(),
            scenario.spec.metrics.confidence,
        );
        let scheduler_metrics = guidellm_report::SchedulerMetrics {
            start_time: window.request_start,
            schedule_start_time: window.request_start,
            schedule_end_time: end_time,
            request_start_time: window.request_start,
            measure_start_time: window.measure_start,
            measure_end_time: window.measure_end,
            request_end_time: window.request_end,
            end_time,
            requests_made: metrics.request_totals.clone(),
            generation_delay,
            runtime_scheduling_lag: scheduling_lag.clone(),
            worker_loop_lag: scheduling_lag,
            runtime_worker_busy_ratio: worker_busy_ratio,
            runtime_global_queue_depth: global_queue_depth,
            dataset_incomplete: !dataset_exhausted.load(Ordering::SeqCst),
            strategy_type: report_strategy_type(&strategy.kind),
            ..guidellm_report::SchedulerMetrics::default()
        };
        let mut warnings = BenchmarkWarningAnalyzer::new(scenario.spec.metrics.warnings.clone())
            .analyze(&scheduler_metrics, &python_metrics);
        if let ArrivalPlan::Scheduled { time_scale, .. } = strategy.arrival {
            if scenario.spec.data.len() == 1 && data.is_trace() {
                let (queue_start, end_queuing) = scheduler.queuing_window();
                warnings.extend(trace_replay_warnings(
                    time_scale,
                    queue_start,
                    end_queuing,
                    &replay_offsets,
                    &trace_warnings::replay_root_queues(&requests),
                    scenario.spec.data_samples(),
                ));
            }
        }
        report.benchmarks.push(GenerativeBenchmark {
            type_: "generative_benchmark".into(),
            config: guidellm_report::BenchmarkConfig {
                id_: Uuid::new_v4().to_string(),
                run_id: run_id.clone(),
                run_index: strategy_index,
                strategy: strategy_value.clone(),
                // Python stores `{constraint_key: initializer.model_dump()}`
                // here. This port has not mapped `ConstraintArgs` onto those
                // initializer shapes yet; keep `{}` rather than emit a
                // Rust-shaped object that Python cannot import.
                constraints: serde_json::json!({}),
                sample_size: scenario.spec.metrics.sample_size,
                warmup: strategy.warmup.clone(),
                cooldown: strategy.cooldown.clone(),
                prefer_response_metrics: scenario.spec.metrics.prefer_response_metrics,
                slo: scenario.spec.metrics.slo.clone(),
                confidence: scenario.spec.metrics.confidence,
                profile: serde_json::to_value(&scenario.spec.profile)
                    .unwrap_or(serde_json::Value::Null),
                // `config.requests` must be an object. The data list is nested under `data`.
                requests: serde_json::json!({
                    "data": serde_json::to_value(&scenario.spec.data)
                        .unwrap_or(serde_json::Value::Null)
                }),
                backend: serde_json::to_value(&scenario.spec.backend)
                    .unwrap_or(serde_json::Value::Null),
                environment: serde_json::json!({"kind": "rust"}),
                warnings: scenario.spec.metrics.warnings.clone(),
            },
            scheduler_state: guidellm_report::SchedulerState {
                start_time: strategy_metrics.start_time.unwrap_or(window.request_start),
                end_time: Some(end_time),
                created_requests: metrics.request_totals.total,
                successful_requests: metrics.request_totals.successful,
                errored_requests: metrics.request_totals.errored,
                cancelled_requests: metrics.request_totals.incomplete,
                processed_requests: metrics.request_totals.total,
                ..guidellm_report::SchedulerState::default()
            },
            scheduler_metrics,
            metrics: python_metrics,
            requests,
            start_time: window.measure_start,
            end_time: window.measure_end,
            duration: window.run_duration(),
            warmup_duration: window.warmup_duration(),
            cooldown_duration: window.cooldown_duration(),
            warnings,
        });

        let saturation = scheduler.constraints_saturation().map(|snap| {
            serde_json::json!({
                "is_over_saturated": snap.is_over_saturated,
                "concurrent_slope": snap.concurrent_slope,
                "concurrent_slope_moe": snap.concurrent_slope_moe,
                "concurrent_n": snap.concurrent_n,
                "ttft_slope": snap.ttft_slope,
                "ttft_slope_moe": snap.ttft_slope_moe,
                "ttft_n": snap.ttft_n,
                "ttft_violations": snap.ttft_violations,
            })
        });
        if let Err(message) = driver.observe(stop_reason, &metrics, saturation, strategy.streams) {
            return Err(BenchmarkError::Message(message));
        }

        if parent_cancel.is_cancelled() || stop_reason == StrategyStopReason::Cancelled {
            break;
        }
        strategy_index += 1;
    }

    feed.stop();

    if let Some(conclusion) = driver.conclusion() {
        info!(conclusion = %conclusion, "profile conclusion");
        report.conclusions.push(conclusion);
    }

    info!(
        strategies_completed = report.benchmarks.len(),
        "benchmark run finished; writing outputs"
    );

    if let Some(ui) = live.as_mut() {
        ui.clear();
    }

    let paths = if deps.console.print_tables {
        write_outputs(&report, &scenario.spec.outputs)?
    } else {
        guidellm_report::write_outputs_files_only(&report, &scenario.spec.outputs)?
    };
    for p in &paths {
        info!(path = %p.display(), "wrote report");
    }

    Ok(report)
}

/// Reload a saved report and re-run its configured output writers (used by
/// `guidellm export`, e.g. to regenerate an HTML/CSV view from `benchmarks.json`).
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

/// Pre-run label for a strategy row's live-console placeholder, before its
/// actual rate/concurrency is known (adaptive profiles fill that in later).
fn prefetch_status(resolved: i64, target: Option<usize>, graphs: usize) -> String {
    if resolved == 0 {
        return "Loading dataset".into();
    }
    match target {
        Some(total) => format!("Buffering dataset ({graphs}/{total} conversations)"),
        None => format!("Buffering full dataset ({graphs} conversations)"),
    }
}

fn strategy_label(profile: &guidellm_config::ProfileArgs, index: usize, _seed: u64) -> String {
    profile
        .strategy_types()
        .get(index)
        .cloned()
        .unwrap_or_else(|| "synchronous".into())
}

/// Request count this strategy will send, used as the `scheduled` preload target.
///
/// A positive `max_requests` wins. Otherwise a positive `min_requests` is used.
/// A count of `0` is no cap.
fn request_prefetch_count(
    constraints: &[guidellm_config::ConstraintArgs],
    index: usize,
) -> Option<u64> {
    let mut max_requests = None;
    let mut min_requests = None;
    for constraint in constraints {
        match constraint {
            guidellm_config::ConstraintArgs::MaxRequests { count: Some(v), .. }
                if max_requests.is_none() =>
            {
                if let Some(n) = v.at(index) {
                    if n > 0 {
                        max_requests = Some(n);
                    }
                }
            }
            guidellm_config::ConstraintArgs::MinRequests { count: Some(v), .. }
                if min_requests.is_none() =>
            {
                if let Some(n) = v.at(index) {
                    if n > 0 {
                        min_requests = Some(n);
                    }
                }
            }
            _ => {}
        }
    }
    max_requests.or(min_requests)
}

/// Tightest finite request-count and duration limits for this strategy index.
fn finite_targets(
    constraints: &[guidellm_config::ConstraintArgs],
    index: usize,
) -> (Option<u64>, Option<f64>) {
    let mut max_requests = None;
    let mut max_seconds = None;
    for constraint in constraints {
        match constraint {
            guidellm_config::ConstraintArgs::MaxRequests { count: Some(v), .. }
            | guidellm_config::ConstraintArgs::MinRequests { count: Some(v), .. } => {
                if let Some(n) = v.at(index) {
                    if n > 0 {
                        max_requests = Some(max_requests.map(|m: u64| m.min(n)).unwrap_or(n));
                    }
                }
            }
            guidellm_config::ConstraintArgs::MaxDuration {
                seconds: Some(v), ..
            } => {
                if let Some(secs) = v.at(index) {
                    if secs > 0.0 {
                        max_seconds = Some(max_seconds.map(|m: f64| m.min(secs)).unwrap_or(secs));
                    }
                }
            }
            _ => {}
        }
    }
    (max_requests, max_seconds)
}

/// Report-facing strategy type. Upstream calls the replay strategy `trace`.
fn report_strategy_type(kind: &str) -> String {
    if kind == "replay" {
        "trace".into()
    } else {
        kind.into()
    }
}

/// Scheduler strategy object. The discriminator is `type_`, not `kind`.
fn strategy_report_value(strategy: &StrategyConfig) -> serde_json::Value {
    let mut value = serde_json::json!({
        "type_": strategy.kind,
    });
    if let Some(users) = strategy.session_limit {
        // `users` strategy dump (Python UsersStrategy parity): user count and
        // ramp. No streams/max_concurrency; think time comes from the dataset.
        let rampup_duration = match &strategy.arrival {
            ArrivalPlan::ClosedLoop {
                rampup_duration, ..
            } => *rampup_duration,
            _ => 0.0,
        };
        return serde_json::json!({
            "type_": strategy.kind,
            "users": users,
            "rampup_duration": rampup_duration,
        });
    }
    if strategy.kind == "concurrent" {
        value["streams"] = serde_json::json!(strategy.streams);
        // Required float on the concurrent strategy. Report the configured
        // ramp; `0.0` means "no ramp".
        let rampup_duration = match &strategy.arrival {
            ArrivalPlan::ClosedLoop {
                rampup_duration, ..
            } => *rampup_duration,
            _ => 0.0,
        };
        value["rampup_duration"] = serde_json::json!(rampup_duration);
    }
    match &strategy.arrival {
        ArrivalPlan::OpenLoop {
            rate,
            max_concurrency,
            ..
        } => {
            value["rate"] = serde_json::json!(rate);
            if let Some(n) = max_concurrency {
                value["max_concurrency"] = serde_json::json!(n);
            }
        }
        ArrivalPlan::ClosedLoop { permits, .. } => {
            if let Some(n) = permits {
                value["max_concurrency"] = serde_json::json!(n);
            }
        }
        ArrivalPlan::Scheduled { time_scale, .. } => {
            value["time_scale"] = serde_json::json!(time_scale);
        }
    }
    value
}

/// Ensure DataArgs reference is used (avoid unused import warnings in some cfgs).
pub fn _data_kind(data: &DataArgs) -> &'static str {
    match data {
        DataArgs::SyntheticText(_) => "synthetic_text",
        DataArgs::SyntheticAudio(_) => "synthetic_audio",
        DataArgs::JsonFile(_) => "json_file",
        DataArgs::ParquetFile(_) => "parquet_file",
        DataArgs::TextFile(_) => "text_file",
        DataArgs::CsvFile(_) => "csv_file",
        DataArgs::ArrowFile(_) => "arrow_file",
        DataArgs::TarFile(_) => "tar_file",
        DataArgs::DbFile(_) => "db_file",
        DataArgs::HuggingFace { .. } => "huggingface",
        DataArgs::TraceSynthetic(_) => "trace_synthetic",
        DataArgs::Mooncake(_) => "mooncake",
        DataArgs::Weka(_) => "weka",
        DataArgs::Otel(_) => "otel",
    }
}

#[cfg(test)]
mod strategy_report_tests {
    use super::*;
    use guidellm_config::TransientPhaseConfig;

    /// Sweep constant runs keep the targeted rate so the HTML label is not constant@0.00.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn open_loop_strategy_records_rate() {
        let strategy = StrategyConfig {
            kind: "constant".into(),
            streams: 0,
            strategy_index: 3,
            warmup: TransientPhaseConfig::default(),
            cooldown: TransientPhaseConfig::default(),
            session_limit: None,
            ramp_scope: guidellm_scheduler::RampScope::Requests,
            arrival: ArrivalPlan::OpenLoop {
                rate: 12.5,
                poisson: false,
                max_concurrency: None,
                rampup_duration: 0.0,
                seed: 1,
            },
        };
        let value = strategy_report_value(&strategy);
        assert_eq!(value["type_"], "constant");
        assert_eq!(value["rate"], 12.5);
        assert!(value.get("max_concurrency").is_none());
    }

    /// Concurrent strategies record the configured ramp, not a hard-coded 0.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn concurrent_strategy_records_configured_ramp() {
        let strategy = StrategyConfig {
            kind: "concurrent".into(),
            streams: 8,
            strategy_index: 0,
            warmup: TransientPhaseConfig::default(),
            cooldown: TransientPhaseConfig::default(),
            session_limit: None,
            ramp_scope: guidellm_scheduler::RampScope::Requests,
            arrival: ArrivalPlan::ClosedLoop {
                permits: Some(8),
                rampup_duration: 3.0,
            },
        };
        let value = strategy_report_value(&strategy);
        assert_eq!(value["type_"], "concurrent");
        assert_eq!(value["streams"], 8);
        assert_eq!(value["rampup_duration"], 3.0);
    }

    /// Users strategies record the user count and ramp (Python parity).
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn users_strategy_records_user_count_and_ramp() {
        let strategy = StrategyConfig {
            kind: "users".into(),
            streams: 8,
            strategy_index: 0,
            warmup: TransientPhaseConfig::default(),
            cooldown: TransientPhaseConfig::default(),
            session_limit: Some(8),
            ramp_scope: guidellm_scheduler::RampScope::Sessions,
            arrival: ArrivalPlan::ClosedLoop {
                permits: Some(8),
                rampup_duration: 5.0,
            },
        };
        let value = strategy_report_value(&strategy);
        assert_eq!(value["type_"], "users");
        assert_eq!(value["users"], 8);
        assert_eq!(value["rampup_duration"], 5.0);
        assert!(value.get("think_time").is_none());
        assert!(value.get("streams").is_none());
        assert!(value.get("max_concurrency").is_none());
    }
}

#[cfg(test)]
mod request_prefetch_tests {
    use super::request_prefetch_count;
    use guidellm_config::{ConstraintArgs, ConstraintValue};

    /// min_requests is a preload count. max_requests wins when both are set.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn min_requests_preloads_when_max_requests_is_absent() {
        let min_only = vec![ConstraintArgs::MinRequests {
            count: Some(ConstraintValue::Scalar(12)),
            stopping_scope: Default::default(),
        }];
        assert_eq!(request_prefetch_count(&min_only, 0), Some(12));

        let both = vec![
            ConstraintArgs::MinRequests {
                count: Some(ConstraintValue::Scalar(12)),
                stopping_scope: Default::default(),
            },
            ConstraintArgs::MaxRequests {
                count: Some(ConstraintValue::Scalar(4)),
                stopping_scope: Default::default(),
            },
        ];
        assert_eq!(request_prefetch_count(&both, 0), Some(4));

        let zero = vec![ConstraintArgs::MinRequests {
            count: Some(ConstraintValue::Scalar(0)),
            stopping_scope: Default::default(),
        }];
        assert_eq!(request_prefetch_count(&zero, 0), None);
    }
}
