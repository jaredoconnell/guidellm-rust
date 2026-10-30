//! Single-process Tokio scheduler for sync/concurrent profiles.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use guidellm_backend::Backend;
use guidellm_config::{ConstraintArgs, ProfileArgs, ScheduleTurn};
use guidellm_schemas::{ConversationGraph, RequestResult, RequestStatus};
use parking_lot::Mutex;
use tokio::sync::{mpsc, Semaphore};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::constraints::{
    CompositeConstraint, ConstraintStartCtx, ConstraintUpdate, SchedulerAction,
};
use crate::dag::DAGExecutionState;

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Why a strategy run ended (drives multi-stream escalation stop).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrategyStopReason {
    /// Data exhausted or normal constraint stop for this strategy only.
    Completed,
    /// A constraint with `stopping_scope=all` fired.
    ConstraintAll,
    /// Parent cancel (ctrl-c).
    Cancelled,
}

/// How request start targets are chosen.
#[derive(Debug, Clone, Copy)]
pub enum ArrivalPlan {
    /// Closed loop. `permits` none means no concurrency cap (throughput).
    ClosedLoop {
        permits: Option<u64>,
        rampup_duration: f64,
    },
    /// Open loop. Poisson ignores `rampup_duration`.
    OpenLoop {
        rate: f64,
        poisson: bool,
        max_concurrency: Option<u64>,
        rampup_duration: f64,
        seed: u64,
    },
    /// Trace replay: targets come from relative timestamps.
    Scheduled {
        time_scale: f64,
        schedule_turn: ScheduleTurn,
    },
}

impl ArrivalPlan {
    pub fn defines_arrival_schedule(self) -> bool {
        matches!(self, Self::Scheduled { .. } | Self::OpenLoop { .. })
    }

    pub fn permits(self) -> usize {
        match self {
            Self::ClosedLoop { permits, .. } => permits.unwrap_or(1_000_000).max(1) as usize,
            Self::OpenLoop {
                max_concurrency, ..
            } => max_concurrency.unwrap_or(1_000_000).max(1) as usize,
            Self::Scheduled { .. } => 1_000_000,
        }
    }
}

/// Offset from the strategy start for a 1-based constant-rate request index.
///
/// Matches Python `AsyncConstantStrategy.next_request_time`: the counter starts
/// at 1, so with no rampup the first request is `1/rate` after start. With
/// rampup the first request is at start.
pub fn constant_offset(index: u64, rate: f64, rampup: f64) -> f64 {
    if rate <= 0.0 {
        return 0.0;
    }
    if rampup > 0.0 {
        let n_rampup = rate * rampup / 2.0;
        if index <= 1 {
            return 0.0;
        }
        if (index as f64) <= n_rampup {
            return (2.0 * index as f64 * rampup / rate).sqrt();
        }
        return rampup + (index as f64 - n_rampup) / rate;
    }
    index as f64 / rate
}

/// Stagger for the first wave of a closed-loop strategy. Later indexes return None.
pub fn closed_loop_ramp(index: u64, permits: u64, rampup: f64) -> Option<f64> {
    if rampup > 0.0 && permits > 0 && index < permits {
        Some(rampup * (index as f64 / permits as f64))
    } else {
        None
    }
}

/// Resolved per-strategy settings (one sweep/concurrent/etc. "row") derived
/// from a [`ProfileArgs`] plus the index of this strategy within its profile.
pub struct StrategyConfig {
    /// Python strategy type name (`synchronous`, `concurrent`, `constant`, ...).
    pub kind: String,
    pub streams: u64,
    pub strategy_index: usize,
    pub warmup: guidellm_config::TransientPhaseConfig,
    pub cooldown: guidellm_config::TransientPhaseConfig,
    pub arrival: ArrivalPlan,
}

impl StrategyConfig {
    /// Resolve the `index`-th strategy out of `profile` into a concrete
    /// arrival plan (closed-loop permits, open-loop rate, or trace replay).
    pub fn from_profile(profile: &ProfileArgs, index: usize, seed: u64) -> Self {
        let rampup = profile.rampup_duration();
        let (kind, streams, arrival) = match profile {
            ProfileArgs::Synchronous { .. } => (
                "synchronous".to_string(),
                1,
                ArrivalPlan::ClosedLoop {
                    permits: Some(1),
                    rampup_duration: rampup,
                },
            ),
            ProfileArgs::Concurrent { streams, .. } | ProfileArgs::Knee { streams, .. } => {
                let n = streams[index.min(streams.len() - 1)];
                (
                    "concurrent".to_string(),
                    n,
                    ArrivalPlan::ClosedLoop {
                        permits: Some(n),
                        rampup_duration: rampup,
                    },
                )
            }
            ProfileArgs::Throughput {
                max_concurrency, ..
            } => (
                "throughput".to_string(),
                max_concurrency.unwrap_or(0),
                ArrivalPlan::ClosedLoop {
                    permits: *max_concurrency,
                    rampup_duration: rampup,
                },
            ),
            ProfileArgs::Constant(args) => {
                let rate = args.rate[index.min(args.rate.len() - 1)];
                (
                    "constant".to_string(),
                    args.max_concurrency.unwrap_or(0),
                    ArrivalPlan::OpenLoop {
                        rate,
                        poisson: false,
                        max_concurrency: args.max_concurrency,
                        rampup_duration: rampup,
                        seed,
                    },
                )
            }
            ProfileArgs::Poisson(args) => {
                let rate = args.rate[index.min(args.rate.len() - 1)];
                (
                    "poisson".to_string(),
                    args.max_concurrency.unwrap_or(0),
                    ArrivalPlan::OpenLoop {
                        rate,
                        poisson: true,
                        max_concurrency: args.max_concurrency,
                        rampup_duration: 0.0,
                        seed,
                    },
                )
            }
            ProfileArgs::Sweep { .. } | ProfileArgs::Goodput { .. } => (
                "synchronous".to_string(),
                1,
                ArrivalPlan::ClosedLoop {
                    permits: Some(1),
                    rampup_duration: rampup,
                },
            ),
            ProfileArgs::Replay {
                time_scale,
                schedule_turn,
                ..
            } => (
                "replay".to_string(),
                1,
                ArrivalPlan::Scheduled {
                    time_scale: *time_scale,
                    schedule_turn: *schedule_turn,
                },
            ),
        };
        Self {
            kind,
            streams,
            strategy_index: index,
            warmup: profile.warmup(),
            cooldown: profile.cooldown(),
            arrival,
        }
    }

    /// Strategy concurrency cap. `None` when the strategy is uncapped.
    ///
    /// An uncapped strategy contributes nothing to automatic prefetch. The
    /// global concurrency ceiling is not used.
    pub fn requests_limit(&self) -> Option<u64> {
        match &self.arrival {
            ArrivalPlan::ClosedLoop { permits, .. } => *permits,
            ArrivalPlan::OpenLoop {
                max_concurrency, ..
            } => *max_concurrency,
            ArrivalPlan::Scheduled { .. } => None,
        }
    }

    /// Replay `time_scale`, when this strategy schedules from trace offsets.
    pub fn replay_time_scale(&self) -> Option<f64> {
        match &self.arrival {
            ArrivalPlan::Scheduled { time_scale, .. } => Some(*time_scale),
            _ => None,
        }
    }

    /// Human-readable strategy label for console/live output, e.g. `constant@2.00`.
    pub fn label(&self) -> String {
        match &self.arrival {
            ArrivalPlan::OpenLoop {
                rate,
                poisson: false,
                ..
            } => format!("constant@{rate:.2}"),
            ArrivalPlan::OpenLoop {
                rate,
                poisson: true,
                ..
            } => format!("poisson@{rate:.2}"),
            ArrivalPlan::ClosedLoop { permits: None, .. } => "throughput@unlimited".into(),
            ArrivalPlan::ClosedLoop {
                permits: Some(n), ..
            } if self.kind == "throughput" => format!("throughput@{n}"),
            ArrivalPlan::ClosedLoop {
                permits: Some(n), ..
            } if self.kind == "concurrent" => format!("concurrent@{n}"),
            ArrivalPlan::Scheduled {
                time_scale,
                schedule_turn,
            } => format!("replay@{time_scale:.2}/{schedule_turn:?}"),
            _ => self.kind.clone(),
        }
    }
}

/// Completion record for one trace node, used by `schedule_turn=idle_gap` to
/// anchor a child's target start on when its parent actually finished.
#[derive(Clone)]
struct TraceCompletion {
    relative_timestamp: Option<f64>,
    duration: f64,
    actual_end: f64,
}

/// Runs one strategy (one row of a profile) to completion: dequeues
/// conversation graphs, paces their first request per the arrival plan, and
/// drives each graph's DAG execution concurrently.
pub struct Scheduler {
    backend: Arc<dyn Backend>,
    constraints: Arc<CompositeConstraint>,
    arrival: ArrivalPlan,
    cancel: CancellationToken,
    generation_delays: Arc<Mutex<Vec<f64>>>,
    /// Unix time when the scheduler stopped taking new conversations.
    end_queuing_time: Mutex<Option<f64>>,
    /// Unix time captured at the start of [`Scheduler::run`].
    run_start: Mutex<f64>,
}

impl Scheduler {
    pub fn new(
        backend: Arc<dyn Backend>,
        constraint_args: &[ConstraintArgs],
        strategy: &StrategyConfig,
        parent_cancel: CancellationToken,
    ) -> Self {
        let constraints = Arc::new(CompositeConstraint::from_args(
            constraint_args,
            strategy.strategy_index,
        ));
        Self {
            backend,
            constraints,
            arrival: strategy.arrival,
            cancel: parent_cancel,
            generation_delays: Arc::new(Mutex::new(Vec::new())),
            end_queuing_time: Mutex::new(None),
            run_start: Mutex::new(0.0),
        }
    }

    /// One sample per conversation: time to materialize the next graph.
    pub fn generation_delays(&self) -> Vec<f64> {
        self.generation_delays.lock().clone()
    }

    /// Clock start and the time queuing stopped, both unix seconds.
    pub fn queuing_window(&self) -> (f64, Option<f64>) {
        (*self.run_start.lock(), *self.end_queuing_time.lock())
    }

    pub fn constraints_saturation(&self) -> Option<crate::SaturationSnapshot> {
        self.constraints.saturation_metadata()
    }

    /// Run until constraints stop; `next_graph` supplies conversation graphs.
    pub async fn run<F>(
        &self,
        next_graph: F,
        results_tx: mpsc::UnboundedSender<RequestResult>,
    ) -> StrategyStopReason
    where
        F: FnMut() -> Option<ConversationGraph> + Send + 'static,
    {
        let stop_queuing = Arc::new(AtomicBool::new(false));
        let stop_all = Arc::new(AtomicBool::new(false));
        let processing_requests = Arc::new(AtomicU64::new(0));
        let strategy_start = Instant::now();
        let permits = self.arrival.permits();
        let semaphore = Arc::new(Semaphore::new(permits));
        let request_index = Arc::new(AtomicU64::new(0));
        let poisson = Arc::new(Mutex::new(PoissonClock::new(match self.arrival {
            ArrivalPlan::OpenLoop {
                poisson: true,
                seed,
                ..
            } => seed,
            _ => 0,
        })));
        let completions: Arc<Mutex<HashMap<(String, String), TraceCompletion>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let bench_start = now();
        *self.run_start.lock() = bench_start;
        let open_clock = OpenLoopClock::from_arrival(self.arrival, bench_start);
        let next_graph = Arc::new(Mutex::new(next_graph));

        // Periodic time-constraint checker.
        {
            let constraints = Arc::clone(&self.constraints);
            let stop_all = Arc::clone(&stop_all);
            let stop_queuing = Arc::clone(&stop_queuing);
            let cancel = self.cancel.clone();
            tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = tokio::time::sleep(Duration::from_millis(50)) => {
                            apply_update(
                                constraints.evaluate_time(),
                                &stop_all,
                                &stop_queuing,
                                &cancel,
                            );
                            if stop_all.load(Ordering::SeqCst) {
                                break;
                            }
                        }
                    }
                }
            });
        }

        let mut join_set = tokio::task::JoinSet::new();

        while !stop_queuing.load(Ordering::SeqCst) && !stop_all.load(Ordering::SeqCst) {
            if self.cancel.is_cancelled() {
                break;
            }
            // Time / global stop before dequeuing another conversation graph.
            apply_update(
                self.constraints.evaluate_time(),
                &stop_all,
                &stop_queuing,
                &self.cancel,
            );
            if stop_queuing.load(Ordering::SeqCst) || stop_all.load(Ordering::SeqCst) {
                break;
            }

            let gen_started = Instant::now();
            let graph = {
                let mut guard = next_graph.lock();
                (guard)()
            };
            let Some(graph) = graph else {
                debug!("data source exhausted");
                break;
            };
            self.generation_delays
                .lock()
                .push(gen_started.elapsed().as_secs_f64());

            // Open-loop rates advance once per request node inside the graph.
            // Replay does not sleep here. A later root in file order must not
            // block a following conversation that is already due. Each node
            // waits for its own send time inside the graph task.
            let scheduled = matches!(self.arrival, ArrivalPlan::Scheduled { .. });
            let planned = if scheduled {
                now()
            } else {
                match self.arrival {
                    ArrivalPlan::OpenLoop { .. } => now(),
                    _ => {
                        let index = request_index.fetch_add(1, Ordering::SeqCst) + 1;
                        planned_start(self.arrival, bench_start, index, &poisson)
                    }
                }
            };
            let wait = planned - now();
            if wait > 0.0 {
                tokio::select! {
                    _ = self.cancel.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_secs_f64(wait)) => {}
                }
            }
            if stop_queuing.load(Ordering::SeqCst) || stop_all.load(Ordering::SeqCst) {
                break;
            }

            let permit = tokio::select! {
                p = semaphore.clone().acquire_owned() => {
                    match p {
                        Ok(p) => p,
                        Err(_) => break,
                    }
                }
                _ = self.cancel.cancelled() => break,
            };

            let backend = Arc::clone(&self.backend);
            let constraints = Arc::clone(&self.constraints);
            let results_tx = results_tx.clone();
            let stop_all_task = Arc::clone(&stop_all);
            let stop_queuing_c = Arc::clone(&stop_queuing);
            let cancel = self.cancel.child_token();
            let processing = Arc::clone(&processing_requests);
            let arrival = self.arrival;
            let completions = Arc::clone(&completions);
            let open_clock = open_clock.clone();

            join_set.spawn(async move {
                let _permit = permit;
                execute_graph(
                    backend,
                    graph,
                    results_tx,
                    cancel,
                    constraints,
                    stop_all_task,
                    stop_queuing_c,
                    processing,
                    strategy_start,
                    arrival,
                    bench_start,
                    planned,
                    completions,
                    open_clock,
                )
                .await;
            });

            if stop_all.load(Ordering::SeqCst) {
                break;
            }
            // Let a root that is already due send before the next graph is cloned.
            if scheduled {
                tokio::task::yield_now().await;
            }
        }

        if self.end_queuing_time.lock().is_none() {
            *self.end_queuing_time.lock() = Some(now());
        }

        info!("waiting for in-flight conversation graphs to finish or cancel");
        if stop_all.load(Ordering::SeqCst) {
            self.cancel.cancel();
        }
        while join_set.join_next().await.is_some() {}

        if self.constraints.triggered_stop_all_scope() {
            StrategyStopReason::ConstraintAll
        } else if self.cancel.is_cancelled() && !stop_all.load(Ordering::SeqCst) {
            // External cancel (e.g. ctrl-c) without a constraint StopAll.
            StrategyStopReason::Cancelled
        } else {
            StrategyStopReason::Completed
        }
    }
}

/// Translate a constraint's requested [`SchedulerAction`] into the shared
/// stop flags (and cancel the token for `StopAll`, which must halt in-flight work too).
fn apply_update(
    update: ConstraintUpdate,
    stop_all: &AtomicBool,
    stop_queuing: &AtomicBool,
    cancel: &CancellationToken,
) {
    match update.action {
        SchedulerAction::StopAll => {
            stop_all.store(true, Ordering::SeqCst);
            stop_queuing.store(true, Ordering::SeqCst);
            cancel.cancel();
        }
        SchedulerAction::StopQueuing => {
            stop_queuing.store(true, Ordering::SeqCst);
        }
        SchedulerAction::Continue => {}
    }
}

/// Drive one conversation graph to completion: repeatedly claim ready DAG
/// nodes (respecting their time-gating and a local per-graph concurrency cap
/// for independent branches), dispatch each to the backend, and feed results
/// back into the DAG state so dependent nodes unblock.
#[allow(clippy::too_many_arguments)]
async fn execute_graph(
    backend: Arc<dyn Backend>,
    graph: ConversationGraph,
    results_tx: mpsc::UnboundedSender<RequestResult>,
    cancel: CancellationToken,
    constraints: Arc<CompositeConstraint>,
    stop_all: Arc<AtomicBool>,
    stop_queuing: Arc<AtomicBool>,
    processing_requests: Arc<AtomicU64>,
    strategy_start: Instant,
    arrival: ArrivalPlan,
    bench_start: f64,
    planned_start: f64,
    completions: Arc<Mutex<HashMap<(String, String), TraceCompletion>>>,
    open_clock: Option<Arc<OpenLoopClock>>,
) {
    let state = Arc::new(Mutex::new(DAGExecutionState::new(graph)));
    // Local concurrency for independent branches within one graph.
    let branch_sem = Arc::new(Semaphore::new(64));
    let mut tasks = tokio::task::JoinSet::new();

    loop {
        if cancel.is_cancelled() || stop_all.load(Ordering::SeqCst) {
            state.lock().abort();
            break;
        }
        // Stop claiming new nodes once queuing is closed; drain in-flight tasks.
        if stop_queuing.load(Ordering::SeqCst) {
            if tasks.is_empty() {
                break;
            }
            let _ = tasks.join_next().await;
            continue;
        }

        let next = { state.lock().next_node_ready_at() };
        let Some((node_id, ready_at)) = next else {
            if tasks.is_empty() {
                break;
            }
            let _ = tasks.join_next().await;
            continue;
        };

        let wait = ready_at - now();
        if wait > 0.0 {
            tokio::select! {
                _ = cancel.cancelled() => {
                    state.lock().abort();
                    break;
                }
                _ = tokio::time::sleep(Duration::from_secs_f64(wait)) => {}
            }
        }

        // Include this request in the concurrent count before constraint hooks.
        let concurrent = processing_requests.fetch_add(1, Ordering::SeqCst) + 1;
        let ctx = ConstraintStartCtx {
            concurrent_requests: concurrent,
            elapsed_secs: strategy_start.elapsed().as_secs_f64(),
        };

        // Each turn/node counts as one request for max_requests.
        // The request that crosses the limit is still executed; further creates stop.
        apply_update(
            constraints.on_created(&ctx),
            &stop_all,
            &stop_queuing,
            &cancel,
        );
        if stop_all.load(Ordering::SeqCst) {
            processing_requests.fetch_sub(1, Ordering::SeqCst);
            state.lock().abort();
            break;
        }

        {
            let mut guard = state.lock();
            if guard.claim_node(&node_id).is_err() {
                processing_requests.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
        }

        // `branch_sem` is never closed, so acquiring a permit cannot fail.
        let permit = branch_sem
            .clone()
            .acquire_owned()
            .await
            .expect("branch_sem is never closed");
        let backend = Arc::clone(&backend);
        let state_c = Arc::clone(&state);
        let results_tx = results_tx.clone();
        let cancel_c = cancel.child_token();
        let constraints_c = Arc::clone(&constraints);
        let stop_all_c = Arc::clone(&stop_all);
        let stop_queuing_c = Arc::clone(&stop_queuing);
        let processing_c = Arc::clone(&processing_requests);
        let completions_c = Arc::clone(&completions);
        // Take the open-loop slot when the node is claimed, not when the
        // graph was admitted, so later turns cannot share the first request's time.
        let open_target = open_clock.as_ref().map(|clock| clock.next_target());

        tasks.spawn(async move {
            let _permit = permit;
            let (request, history, mut info) = {
                let guard = state_c.lock();
                // `claim_node` just confirmed `node_id` is in the graph, and
                // `graph.nodes` never changes after construction.
                let node = guard
                    .graph()
                    .nodes
                    .get(&node_id)
                    .expect("claim_node validated node_id above");
                let request = node.request.clone();
                let history = guard.assemble_history(&node_id);
                let mut info = guard
                    .graph()
                    .request_infos
                    .get(&node_id)
                    .cloned()
                    .unwrap_or_else(|| guidellm_schemas::RequestInfo::new_for_node(&node_id));
                fill_trace_settings(&mut info.settings, &node.settings);
                info.conversation_id = Some(guard.graph().graph_id.clone());
                info.node_id = Some(node_id.clone());
                info.agent_id = Some(node.agent_id.clone());
                info.history_len = history.len() as u64;
                info.turn_index = guard.compute_turn_index(&node_id);
                info.scheduler_start_time = now();
                (request, history, info)
            };
            let dequeued_at = now();
            // `queued` is when the loader accepted the graph. A missing stamp
            // means this graph did not come from the feed.
            if info.timings.queued.is_none() {
                info.timings.queued = Some(dequeued_at);
            }
            info.timings.dequeued = Some(dequeued_at);
            info.timings.scheduled_at = Some(dequeued_at);
            let target = if let Some(target) = open_target {
                target
            } else if matches!(arrival, ArrivalPlan::Scheduled { .. }) {
                scheduled_target(&arrival, bench_start, &info, &completions_c)
            } else {
                planned_start
            };
            info.timings.targeted_start = Some(target);
            let wait = target - now();
            if wait > 0.0 {
                tokio::select! {
                    _ = cancel_c.cancelled() => {
                        state_c.lock().abort();
                        processing_c.fetch_sub(1, Ordering::SeqCst);
                        return;
                    }
                    _ = tokio::time::sleep(Duration::from_secs_f64(wait)) => {}
                }
            }

            let outcome = if request.skip_backend {
                info.timings.request_start = Some(now());
                info.timings.request_end = Some(now());
                info.status = RequestStatus::Completed;
                Ok(guidellm_backend::ResolveOutcome {
                    info: info.clone(),
                    response: guidellm_schemas::GenerationResponse {
                        text: Some(String::new()),
                        ..Default::default()
                    },
                    request_args: None,
                })
            } else {
                backend
                    .resolve(&request, info, &history, cancel_c.clone())
                    .await
            };

            let info = match outcome {
                Ok(outcome) => {
                    let mut info = outcome.info;
                    info.timings.finalized = Some(now());
                    let response = outcome.response;
                    record_trace_completion(&arrival, &completions_c, &info);
                    {
                        let mut guard = state_c.lock();
                        if info.status == RequestStatus::Errored
                            || info.error.as_deref()
                                == Some(guidellm_schemas::TOOL_CALL_MISSING_STOP)
                        {
                            guard.abort();
                        }
                        guard.mark_completed(&node_id, request.clone(), Some(response.clone()));
                    }
                    let _ = results_tx.send(RequestResult {
                        request,
                        response: Some(response),
                        info: info.clone(),
                        request_args: outcome.request_args,
                    });
                    info
                }
                Err(e) => {
                    warn!(error = %e, node = %node_id, "backend resolve failed");
                    let mut info = guidellm_schemas::RequestInfo::new_for_node(&node_id);
                    info.status = RequestStatus::Errored;
                    info.error = Some(e.to_string());
                    info.timings.finalized = Some(now());
                    state_c.lock().abort();
                    let _ = results_tx.send(RequestResult {
                        request,
                        response: None,
                        info: info.clone(),
                        request_args: None,
                    });
                    info
                }
            };

            processing_c.fetch_sub(1, Ordering::SeqCst);
            apply_update(
                constraints_c.on_processed(&info),
                &stop_all_c,
                &stop_queuing_c,
                &cancel_c,
            );
        });
    }

    while tasks.join_next().await.is_some() {}
}

/// Tiny deterministic RNG so Poisson arrivals are reproducible without a new crate.
struct PoissonClock {
    state: u64,
    offset: Option<f64>,
}

impl PoissonClock {
    fn new(seed: u64) -> Self {
        Self {
            state: seed | 1,
            offset: None,
        }
    }

    /// Next absolute arrival. `rate` is events per second.
    fn next_arrival(&mut self, start: f64, rate: f64) -> f64 {
        let base = self.offset.unwrap_or(start);
        let u = self.next_unit();
        let delay = if rate > 0.0 {
            -(1.0 - u).ln() / rate
        } else {
            0.0
        };
        let at = base + delay;
        self.offset = Some(at);
        at
    }

    fn next_unit(&mut self) -> f64 {
        // xorshift64* mapped into (0, 1).
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        let unit = (x >> 11) as f64 / ((1u64 << 53) as f64);
        unit.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
    }
}

/// Copy trace scheduling fields from the node when the request info omitted them.
fn fill_trace_settings(
    info: &mut guidellm_schemas::RequestSettings,
    node: &guidellm_schemas::RequestSettings,
) {
    if info.relative_timestamp.is_none() {
        info.relative_timestamp = node.relative_timestamp;
    }
    if info.trace_duration.is_none() {
        info.trace_duration = node.trace_duration;
    }
    if info.think_time.is_none() {
        info.think_time = node.think_time;
    }
    if info.requeue_delay.is_none() {
        info.requeue_delay = node.requeue_delay;
    }
}

/// Shared open-loop clock so every request node, not every conversation, takes a slot.
struct OpenLoopClock {
    arrival: ArrivalPlan,
    bench_start: f64,
    index: AtomicU64,
    poisson: Mutex<PoissonClock>,
}

impl OpenLoopClock {
    fn from_arrival(arrival: ArrivalPlan, bench_start: f64) -> Option<Arc<Self>> {
        let seed = match arrival {
            ArrivalPlan::OpenLoop {
                poisson: true,
                seed,
                ..
            } => seed,
            ArrivalPlan::OpenLoop { .. } => 0,
            _ => return None,
        };
        Some(Arc::new(Self {
            arrival,
            bench_start,
            index: AtomicU64::new(0),
            poisson: Mutex::new(PoissonClock::new(seed)),
        }))
    }

    /// Next absolute send time. Constant rate uses a 1-based index; Poisson
    /// advances its own clock.
    fn next_target(&self) -> f64 {
        match self.arrival {
            ArrivalPlan::OpenLoop {
                rate,
                poisson: false,
                rampup_duration,
                ..
            } => {
                let index = self.index.fetch_add(1, Ordering::SeqCst) + 1;
                self.bench_start + constant_offset(index, rate, rampup_duration)
            }
            ArrivalPlan::OpenLoop {
                rate,
                poisson: true,
                ..
            } => self.poisson.lock().next_arrival(self.bench_start, rate),
            _ => now(),
        }
    }
}

/// Target absolute start time for the `index`-th new conversation (per the
/// strategy's arrival plan); scheduled-replay graphs resolve per-node instead
/// (see [`scheduled_target`]), so this just returns `now()` for them.
fn planned_start(
    arrival: ArrivalPlan,
    bench_start: f64,
    index: u64,
    poisson: &Mutex<PoissonClock>,
) -> f64 {
    match arrival {
        ArrivalPlan::ClosedLoop {
            permits,
            rampup_duration,
        } => {
            if let Some(n) = permits {
                if let Some(offset) = closed_loop_ramp(index, n, rampup_duration) {
                    return bench_start + offset;
                }
            }
            now()
        }
        ArrivalPlan::OpenLoop {
            rate,
            poisson: false,
            rampup_duration,
            ..
        } => bench_start + constant_offset(index, rate, rampup_duration),
        ArrivalPlan::OpenLoop {
            rate,
            poisson: true,
            ..
        } => poisson.lock().next_arrival(bench_start, rate),
        ArrivalPlan::Scheduled { .. } => now(),
    }
}

/// Target absolute start time for one node of a trace-replay graph. For
/// `Timestamp` mode this is just `bench_start + time_scale * relative_timestamp`.
/// For `IdleGap` mode, it's anchored on when each parent actually finished
/// plus the recorded idle gap, so delays propagate down the conversation
/// instead of replaying the original absolute schedule.
fn scheduled_target(
    arrival: &ArrivalPlan,
    bench_start: f64,
    info: &guidellm_schemas::RequestInfo,
    completions: &Mutex<HashMap<(String, String), TraceCompletion>>,
) -> f64 {
    let ArrivalPlan::Scheduled {
        time_scale,
        schedule_turn,
    } = *arrival
    else {
        return now();
    };
    let absolute = match info.settings.relative_timestamp {
        Some(relative) => bench_start + time_scale * relative,
        None => bench_start,
    };
    if schedule_turn != ScheduleTurn::IdleGap || info.parent_node_ids.is_empty() {
        return absolute;
    }
    let conv = info.conversation_id.clone().unwrap_or_default();
    let recorded = completions.lock();
    let mut targets = Vec::new();
    for parent_id in &info.parent_node_ids {
        let Some(parent) = recorded.get(&(conv.clone(), parent_id.clone())) else {
            targets.push(absolute);
            continue;
        };
        let idle = if let Some(think) = info.settings.think_time {
            think.max(0.0)
        } else {
            let Some(child_ts) = info.settings.relative_timestamp else {
                targets.push(absolute);
                continue;
            };
            let Some(parent_ts) = parent.relative_timestamp else {
                targets.push(absolute);
                continue;
            };
            (child_ts - parent_ts - parent.duration).max(0.0)
        };
        targets.push(parent.actual_end + time_scale * idle);
    }
    targets.into_iter().reduce(f64::max).unwrap_or(absolute)
}

/// Record a finished trace node's actual completion time (idle-gap mode only)
/// so its children's [`scheduled_target`] can anchor on it.
fn record_trace_completion(
    arrival: &ArrivalPlan,
    completions: &Mutex<HashMap<(String, String), TraceCompletion>>,
    info: &guidellm_schemas::RequestInfo,
) {
    let ArrivalPlan::Scheduled {
        schedule_turn: ScheduleTurn::IdleGap,
        ..
    } = *arrival
    else {
        return;
    };
    let Some(node_id) = info.node_id.clone() else {
        return;
    };
    let Some(actual_end) = info.timings.request_end.or(info.timings.resolve_end) else {
        return;
    };
    let conv = info.conversation_id.clone().unwrap_or_default();
    completions.lock().insert(
        (conv, node_id),
        TraceCompletion {
            relative_timestamp: info.settings.relative_timestamp,
            duration: info.settings.trace_duration.unwrap_or(0.0),
            actual_end,
        },
    );
}

#[cfg(test)]
mod arrival_tests {
    use super::*;
    use guidellm_schemas::RequestInfo;

    /// idle_gap anchors on the predecessor's actual end plus the leftover gap.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn idle_gap_uses_parent_completion() {
        let plan = ArrivalPlan::Scheduled {
            time_scale: 2.0,
            schedule_turn: ScheduleTurn::IdleGap,
        };
        let mut info = RequestInfo::new_for_node("child");
        info.conversation_id = Some("c".into());
        info.parent_node_ids = vec!["parent".into()];
        info.settings.relative_timestamp = Some(10.0);
        let completions = Mutex::new(HashMap::from([(
            ("c".into(), "parent".into()),
            TraceCompletion {
                relative_timestamp: Some(4.0),
                duration: 1.0,
                actual_end: 100.0,
            },
        )]));
        let target = scheduled_target(&plan, 50.0, &info, &completions);
        // gap = 10 - 4 - 1 = 5; target = 100 + 2 * 5
        assert!((target - 110.0).abs() < 1e-9);
    }

    /// Constant rate uses a 1-based index; rampup puts the first request at t=0.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn constant_offset_matches_python_index() {
        assert!((constant_offset(1, 2.0, 0.0) - 0.5).abs() < 1e-9);
        assert!((constant_offset(2, 2.0, 0.0) - 1.0).abs() < 1e-9);
        assert!((constant_offset(1, 4.0, 2.0)).abs() < 1e-9);
        let mid = constant_offset(2, 4.0, 2.0);
        assert!(mid > 0.0 && mid < 2.0, "mid={mid}");
    }

    /// timestamp mode ignores predecessor completion and uses the trace clock.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn timestamp_mode_is_absolute() {
        let plan = ArrivalPlan::Scheduled {
            time_scale: 2.0,
            schedule_turn: ScheduleTurn::Timestamp,
        };
        let mut info = RequestInfo::new_for_node("child");
        info.parent_node_ids = vec!["parent".into()];
        info.settings.relative_timestamp = Some(10.0);
        let completions = Mutex::new(HashMap::new());
        let target = scheduled_target(&plan, 50.0, &info, &completions);
        assert!((target - 70.0).abs() < 1e-9);
    }

    /// think_time is the idle gap, even when the timestamp delta is larger.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn idle_gap_prefers_think_time() {
        let plan = ArrivalPlan::Scheduled {
            time_scale: 1.0,
            schedule_turn: ScheduleTurn::IdleGap,
        };
        let mut info = RequestInfo::new_for_node("child");
        info.conversation_id = Some("c".into());
        info.parent_node_ids = vec!["parent".into()];
        info.settings.relative_timestamp = Some(10.0);
        info.settings.think_time = Some(0.25);
        let completions = Mutex::new(HashMap::from([(
            ("c".into(), "parent".into()),
            TraceCompletion {
                relative_timestamp: Some(4.0),
                duration: 1.0,
                actual_end: 100.0,
            },
        )]));
        let target = scheduled_target(&plan, 50.0, &info, &completions);
        assert!((target - 100.25).abs() < 1e-9);
    }
}
