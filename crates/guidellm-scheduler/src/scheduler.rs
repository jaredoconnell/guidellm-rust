//! Single-process Tokio scheduler for sync/concurrent profiles.

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures::FutureExt;
use guidellm_backend::Backend;
use guidellm_config::{ConstraintArgs, MultiturnReasoning, ProfileArgs, ScheduleTurn};
use guidellm_schemas::{ConversationGraph, RequestResult, RequestStatus};
use parking_lot::Mutex;
use thiserror::Error;
use tokio::sync::{mpsc, Semaphore};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::constraints::{
    CompositeConstraint, ConstraintStartCtx, ConstraintUpdate, SchedulerAction,
};
use crate::dag::DAGExecutionState;

/// Max in-flight conversation graphs for profiles without a session cap.
///
/// Purely an admission/memory bound: measured request concurrency comes from
/// the per-node request semaphore and is never capped by this value unless the
/// strategy's own request limit is larger.
const GRAPH_ADMISSION_PERMITS: usize = 4096;

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Convert a float-seconds delay without panicking.
///
/// Python's `asyncio.sleep` accepts any float; unrepresentable delays simply
/// never fire. Tokio treats `Duration::MAX` as a far-future deadline, so that
/// is the closest equivalent here. Non-positive/NaN delays are immediate.
fn duration_from_secs(seconds: f64) -> Duration {
    if seconds > 0.0 {
        Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX)
    } else {
        Duration::ZERO
    }
}

/// Timer resolution subtracted from each loop-lag sample.
///
/// Python subtracts 1 ms because uvloop timers fire to the millisecond; a
/// sample at or under that bound is not evidence of a late runtime.
const LOOP_LAG_TIMER_RESOLUTION_SEC: f64 = 0.001;

/// Mean seconds between loop-lag samples, matching Python's default interval.
const LOOP_LAG_INTERVAL_SEC: f64 = 0.1;

/// A lag sample only counts when a worker was at least this busy during the
/// interval. Below it, timer jitter is OS noise rather than request delay.
const RUNTIME_ACTIVE_BUSY_RATIO: f64 = 0.1;

/// Pseudo-random exponential interval for loop-lag sampling.
///
/// Python spaces its samples exponentially so they do not stay in phase with a
/// periodic stall. This is a small xorshift generator so the scheduler needs no
/// additional dependency.
struct ExponentialInterval {
    state: u64,
    mean_secs: f64,
}

impl ExponentialInterval {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.max(1),
            mean_secs: LOOP_LAG_INTERVAL_SEC,
        }
    }

    fn next(&mut self) -> Duration {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        // +0.5 keeps the uniform draw strictly inside (0, 1).
        let unit = ((self.state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        duration_from_secs(-unit.ln() * self.mean_secs)
    }
}

/// Correct a loop-lag sample for timer resolution, clamped at zero.
fn corrected_loop_lag(elapsed: Duration, delay: Duration) -> f64 {
    (elapsed.as_secs_f64() - delay.as_secs_f64() - LOOP_LAG_TIMER_RESOLUTION_SEC).max(0.0)
}

/// One ramp position per conversation: its first root in graph order.
///
/// Python uses the node's topological index (`preceding_nodes == 0`). A graph
/// is admitted as one session here, so choosing one root gives the same
/// one-position-per-session behavior, including for branched graphs.
fn ramp_root(graph: &ConversationGraph) -> Option<String> {
    graph
        .nodes
        .keys()
        .find(|id| !graph.edges.iter().any(|edge| &edge.target_node_id == *id))
        .or_else(|| graph.nodes.keys().next())
        .cloned()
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

/// A failure that must abort the benchmark instead of reporting completion.
#[derive(Debug, Error)]
pub enum SchedulerError {
    /// The graph-source callback failed (for example, a streaming dataset).
    #[error("dataset source failed: {0}")]
    Data(String),
    /// A conversation graph failed validation.
    #[error(transparent)]
    Graph(#[from] guidellm_schemas::GraphError),
    /// A graph task ended without returning a result (runtime shutdown/abort).
    #[error("conversation graph task failed: {0}")]
    GraphTask(#[source] tokio::task::JoinError),
    /// A graph task panicked.
    #[error("conversation graph '{graph}' task panicked: {message}")]
    GraphPanic { graph: String, message: String },
    /// A node task ended without returning a result (runtime shutdown/abort).
    #[error("a node task in conversation graph '{graph}' failed: {source}")]
    NodeTask {
        graph: String,
        #[source]
        source: tokio::task::JoinError,
    },
    /// A scheduler monitor task ended without returning a result.
    #[error("scheduler monitor task failed: {0}")]
    MonitorTask(#[source] tokio::task::JoinError),
    /// A node task panicked.
    #[error("node '{node}' in conversation graph '{graph}' failed: {message}")]
    NodePanic {
        graph: String,
        node: String,
        message: String,
    },
}

/// Decrements the in-flight request counter exactly once, including on unwind.
struct InFlightGuard {
    counter: Arc<AtomicU64>,
    released: bool,
}

impl InFlightGuard {
    /// Take ownership of a count already incremented with `fetch_add`.
    fn hold(counter: Arc<AtomicU64>) -> Self {
        Self {
            counter,
            released: false,
        }
    }

    fn release(&mut self) {
        if !self.released {
            self.released = true;
            self.counter.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.release();
    }
}

/// Best-effort text for a caught panic payload.
fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "panic".to_string()
    }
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

    /// Request concurrency permits. Zero is clamped to one; config validation
    /// should reject a zero stream/user count, but programmatic callers can
    /// still reach this clamp.
    ///
    /// Oversized values clamp to [`Semaphore::MAX_PERMITS`], which is
    /// functionally unbounded and keeps `Semaphore::new` from panicking (and
    /// `u64 -> usize` truncation on 32-bit targets from reaching zero).
    pub fn permits(self) -> usize {
        let raw = match self {
            Self::ClosedLoop { permits, .. } => permits.unwrap_or(1_000_000),
            Self::OpenLoop {
                max_concurrency, ..
            } => max_concurrency.unwrap_or(1_000_000),
            Self::Scheduled { .. } => 1_000_000,
        };
        usize::try_from(raw)
            .unwrap_or(usize::MAX)
            .clamp(1, Semaphore::MAX_PERMITS)
    }

    /// Whether completed turns gate their children by dataset `requeue_delay`.
    ///
    /// Trace replay computes its own between-turn timing, so it opts out.
    pub fn uses_dataset_requeue_delay(self) -> bool {
        !matches!(self, Self::Scheduled { .. })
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
        // During rampup, arrival spacing grows so the first `n_rampup`
        // samples lie on a square-root curve; afterwards the rate is constant.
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
///
/// `Requests` keeps Python's `ConcurrentStrategy` boundary (`1-based index <
/// permits`). `Sessions` uses Python's `UsersStrategy` boundary (`1-based index
/// <= permits`), so the last of the first `permits` sessions gets the full ramp.
pub fn closed_loop_ramp(index: u64, permits: u64, rampup: f64, scope: RampScope) -> Option<f64> {
    let in_window = match scope {
        RampScope::Requests => index < permits,
        RampScope::Sessions => index <= permits,
    };
    if rampup > 0.0 && permits > 0 && in_window {
        Some(rampup * (index as f64 / permits as f64))
    } else {
        None
    }
}

/// Which counter controls closed-loop ramp positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RampScope {
    /// One position per request (Python `ConcurrentStrategy`: 1-based `k < streams`).
    #[default]
    Requests,
    /// One position per session (Python `UsersStrategy`: 1-based `k <= users`).
    Sessions,
}

/// Closed-loop start target for one conversation graph.
///
/// `Uniform` gives every node the same target. `Root` delays only the graph's
/// designated ramp root; sibling roots and follow-up turns use `base`, which
/// is normally the benchmark start and therefore already in the past.
#[derive(Debug, Clone, Copy)]
pub enum GraphStart {
    Uniform(f64),
    Root { base: f64, root: f64 },
}

impl GraphStart {
    /// Target for one node. `is_ramp_root` is only meaningful for `Root`.
    pub fn node_target(self, is_ramp_root: bool) -> f64 {
        match self {
            Self::Uniform(target) => target,
            Self::Root { base, root } => {
                if is_ramp_root {
                    root
                } else {
                    base
                }
            }
        }
    }

    /// Target the dispatch loop should wait for before spawning, if any.
    ///
    /// `Root` returns `None` so the graph task itself sleeps; that lets a
    /// session slot admit the next conversation immediately when one finishes.
    fn dispatch_target(self) -> Option<f64> {
        match self {
            Self::Uniform(target) => Some(target),
            Self::Root { .. } => None,
        }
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
    /// Maximum active conversation sessions; `Some(users)` for the users profile.
    pub session_limit: Option<u64>,
    /// How the closed-loop ramp counter is consumed.
    pub ramp_scope: RampScope,
}

impl StrategyConfig {
    /// Resolve the `index`-th strategy out of `profile` into a concrete
    /// arrival plan (closed-loop permits, open-loop rate, or trace replay).
    pub fn from_profile(profile: &ProfileArgs, index: usize, seed: u64) -> Self {
        let rampup = profile.rampup_duration();
        let (kind, streams, arrival, session_limit, ramp_scope) = match profile {
            ProfileArgs::Synchronous { .. } => (
                "synchronous".to_string(),
                1,
                ArrivalPlan::ClosedLoop {
                    permits: Some(1),
                    rampup_duration: rampup,
                },
                None,
                RampScope::Requests,
            ),
            ProfileArgs::Concurrent { streams, .. } => {
                let n = streams[index.min(streams.len().saturating_sub(1))];
                (
                    "concurrent".to_string(),
                    n,
                    ArrivalPlan::ClosedLoop {
                        permits: Some(n),
                        rampup_duration: rampup,
                    },
                    None,
                    RampScope::Requests,
                )
            }
            ProfileArgs::Knee(args) => {
                let streams = args.resolved_initial_streams();
                let n = streams
                    .get(index)
                    .or_else(|| streams.last())
                    .copied()
                    .unwrap_or(1);
                (
                    "concurrent".to_string(),
                    n,
                    ArrivalPlan::ClosedLoop {
                        permits: Some(n),
                        rampup_duration: rampup,
                    },
                    None,
                    RampScope::Requests,
                )
            }
            ProfileArgs::Users(args) => {
                // `users` is validated non-empty; index past the end (adaptive
                // callers) reuses the last entry rather than panicking.
                let n = args.users.get(index).copied().unwrap_or(1);
                (
                    "users".to_string(),
                    n,
                    ArrivalPlan::ClosedLoop {
                        permits: Some(n),
                        rampup_duration: rampup,
                    },
                    Some(n),
                    RampScope::Sessions,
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
                None,
                RampScope::Requests,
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
                    None,
                    RampScope::Requests,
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
                    None,
                    RampScope::Requests,
                )
            }
            ProfileArgs::Sweep { .. } | ProfileArgs::Goodput { .. } => (
                "synchronous".to_string(),
                1,
                ArrivalPlan::ClosedLoop {
                    permits: Some(1),
                    rampup_duration: rampup,
                },
                None,
                RampScope::Requests,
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
                None,
                RampScope::Requests,
            ),
        };
        Self {
            kind,
            streams,
            strategy_index: index,
            warmup: profile.warmup(),
            cooldown: profile.cooldown(),
            arrival,
            session_limit,
            ramp_scope,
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
            ArrivalPlan::ClosedLoop {
                permits: Some(n), ..
            } if self.kind == "users" => format!("users@{n}"),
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
    session_limit: Option<u64>,
    ramp_scope: RampScope,
    cancel: CancellationToken,
    generation_delays: Arc<Mutex<Vec<f64>>>,
    /// How late the periodic constraint timer woke, in seconds.
    runtime_scheduling_lags: Arc<Mutex<Vec<f64>>>,
    /// Per-worker busy fraction sampled on each constraint tick.
    runtime_worker_busy_ratios: Arc<Mutex<Vec<f64>>>,
    /// Global runtime queue depth sampled on each constraint tick.
    runtime_global_queue_depths: Arc<Mutex<Vec<f64>>>,
    /// Unix time when the scheduler stopped taking new conversations.
    end_queuing_time: Mutex<Option<f64>>,
    /// Unix time captured at the start of [`Scheduler::run`].
    run_start: Mutex<f64>,
    /// How prior-turn reasoning is formatted into replayed history.
    history_reasoning: MultiturnReasoning,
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
            session_limit: strategy.session_limit,
            ramp_scope: strategy.ramp_scope,
            cancel: parent_cancel,
            generation_delays: Arc::new(Mutex::new(Vec::new())),
            runtime_scheduling_lags: Arc::new(Mutex::new(Vec::new())),
            runtime_worker_busy_ratios: Arc::new(Mutex::new(Vec::new())),
            runtime_global_queue_depths: Arc::new(Mutex::new(Vec::new())),
            end_queuing_time: Mutex::new(None),
            run_start: Mutex::new(0.0),
            history_reasoning: MultiturnReasoning::default(),
        }
    }

    /// Configure how prior-turn reasoning is included in history.
    pub fn with_multiturn_reasoning(mut self, mode: MultiturnReasoning) -> Self {
        self.history_reasoning = mode;
        self
    }

    /// One sample per conversation: time to materialize the next graph.
    pub fn generation_delays(&self) -> Vec<f64> {
        self.generation_delays.lock().clone()
    }

    /// Drain the generation-delay samples once producers have stopped.
    pub fn take_generation_delays(&self) -> Vec<f64> {
        std::mem::take(&mut *self.generation_delays.lock())
    }

    /// How late the periodic constraint timer woke, one sample per tick.
    pub fn runtime_scheduling_lags(&self) -> Vec<f64> {
        self.runtime_scheduling_lags.lock().clone()
    }

    /// Drain the scheduling-lag samples once producers have stopped.
    pub fn take_runtime_scheduling_lags(&self) -> Vec<f64> {
        std::mem::take(&mut *self.runtime_scheduling_lags.lock())
    }

    /// Per-worker busy fraction sampled on each constraint tick.
    pub fn runtime_worker_busy_ratios(&self) -> Vec<f64> {
        self.runtime_worker_busy_ratios.lock().clone()
    }

    /// Drain the worker-busy-ratio samples once producers have stopped.
    pub fn take_runtime_worker_busy_ratios(&self) -> Vec<f64> {
        std::mem::take(&mut *self.runtime_worker_busy_ratios.lock())
    }

    /// Global runtime queue depth sampled on each constraint tick.
    pub fn runtime_global_queue_depths(&self) -> Vec<f64> {
        self.runtime_global_queue_depths.lock().clone()
    }

    /// Drain the queue-depth samples once producers have stopped.
    pub fn take_runtime_global_queue_depths(&self) -> Vec<f64> {
        std::mem::take(&mut *self.runtime_global_queue_depths.lock())
    }

    /// Clock start and the time queuing stopped, both unix seconds.
    pub fn queuing_window(&self) -> (f64, Option<f64>) {
        (*self.run_start.lock(), *self.end_queuing_time.lock())
    }

    pub fn constraints_saturation(&self) -> Option<crate::SaturationSnapshot> {
        self.constraints.saturation_metadata()
    }

    /// Run until constraints stop; `next_graph` supplies conversation graphs.
    ///
    /// Returns the stop reason, or the first task/source failure after all
    /// in-flight work has been drained.
    pub async fn run<F>(
        &self,
        mut next_graph: F,
        results_tx: mpsc::UnboundedSender<RequestResult>,
    ) -> Result<StrategyStopReason, SchedulerError>
    where
        F: FnMut() -> Result<Option<ConversationGraph>, SchedulerError>,
    {
        let stop_queuing = Arc::new(AtomicBool::new(false));
        let stop_all = Arc::new(AtomicBool::new(false));
        let processing_requests = Arc::new(AtomicU64::new(0));
        self.runtime_scheduling_lags.lock().clear();
        self.runtime_worker_busy_ratios.lock().clear();
        self.runtime_global_queue_depths.lock().clear();
        let strategy_start = Instant::now();
        let request_permits = self.arrival.permits();
        // Per-request concurrency cap for every profile.
        let request_sem = Arc::new(Semaphore::new(request_permits));
        // One graph permit per active session for users; for other profiles a
        // generous admission bound so graph tasks/memory stay finite without
        // capping measured request concurrency.
        let graph_sem = Arc::new(Semaphore::new(match self.session_limit {
            Some(limit) => usize::try_from(limit)
                .unwrap_or(Semaphore::MAX_PERMITS)
                .clamp(1, Semaphore::MAX_PERMITS),
            None => request_permits.max(GRAPH_ADMISSION_PERMITS),
        }));
        let request_index = Arc::new(AtomicU64::new(0));
        let bench_start = now();
        *self.run_start.lock() = bench_start;
        let open_clock = OpenLoopClock::from_arrival(self.arrival, bench_start);
        let mut first_error: Option<SchedulerError> = None;

        // Periodic time-constraint checker.
        let checker_stop = CancellationToken::new();
        let checker = {
            let constraints = Arc::clone(&self.constraints);
            let stop_all = Arc::clone(&stop_all);
            let stop_queuing = Arc::clone(&stop_queuing);
            let cancel = self.cancel.clone();
            let checker_stop = checker_stop.clone();
            tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = checker_stop.cancelled() => break,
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
            })
        };

        // Runtime health probe. Loop lag follows Python's monitor: exponential
        // sample spacing and a 1 ms timer-resolution allowance. A sample only
        // counts when a Tokio worker was busy during the interval; otherwise
        // OS timer jitter does not mean request processing was late.
        let lag_samples = Arc::clone(&self.runtime_scheduling_lags);
        let busy_samples = Arc::clone(&self.runtime_worker_busy_ratios);
        let queue_samples = Arc::clone(&self.runtime_global_queue_depths);
        let lag_cancel = self.cancel.clone();
        let lag_stop = checker_stop.clone();
        let lag_seed = (bench_start * 1e9) as u64;
        let lag_probe = tokio::spawn(async move {
            let runtime_metrics = tokio::runtime::Handle::current().metrics();
            #[cfg(target_has_atomic = "64")]
            let mut previous_busy: Vec<Duration> = (0..runtime_metrics.num_workers())
                .map(|worker| runtime_metrics.worker_total_busy_duration(worker))
                .collect();
            let mut interval = ExponentialInterval::new(lag_seed);
            let mut first = true;
            loop {
                let delay = if first {
                    first = false;
                    Duration::from_millis(1)
                } else {
                    interval.next()
                };
                let start = tokio::time::Instant::now();
                tokio::select! {
                    _ = lag_cancel.cancelled() => break,
                    _ = lag_stop.cancelled() => break,
                    _ = tokio::time::sleep(delay) => {
                        let elapsed = start.elapsed();
                        let elapsed_secs = elapsed.as_secs_f64();
                        let queue_depth = runtime_metrics.global_queue_depth();
                        queue_samples.lock().push(queue_depth as f64);
                        let mut max_ratio = 0.0_f64;
                        #[cfg(target_has_atomic = "64")]
                        {
                            if elapsed_secs > 0.0 {
                                let mut ratios = Vec::with_capacity(previous_busy.len());
                                for (worker, previous) in previous_busy.iter_mut().enumerate() {
                                    let busy =
                                        runtime_metrics.worker_total_busy_duration(worker);
                                    let delta = busy.saturating_sub(*previous);
                                    *previous = busy;
                                    let ratio =
                                        (delta.as_secs_f64() / elapsed_secs).clamp(0.0, 1.0);
                                    max_ratio = max_ratio.max(ratio);
                                    ratios.push(ratio);
                                }
                                busy_samples.lock().extend(ratios);
                            }
                        }
                        let active = max_ratio >= RUNTIME_ACTIVE_BUSY_RATIO || queue_depth > 0;
                        let lag = corrected_loop_lag(elapsed, delay);
                        lag_samples
                            .lock()
                            .push(if active { lag } else { 0.0 });
                    }
                }
            }
        });

        let mut join_set = tokio::task::JoinSet::new();

        // Admission loop: reserve a graph slot, pull one conversation, choose
        // its start policy (open-loop target, users ramp root, or closed-loop
        // target), and spawn its DAG task. Stop flags are rechecked after each
        // await so a stop can land while a slot is being acquired.
        while !stop_queuing.load(Ordering::SeqCst) && !stop_all.load(Ordering::SeqCst) {
            if self.cancel.is_cancelled() {
                break;
            }
            // Tokio retains completed tasks in a JoinSet until they are
            // collected, so drain them as admission proceeds. A failure stops
            // admission; the final drain below still cleans up the rest.
            let mut graph_failed = false;
            while let Some(joined) = join_set.try_join_next() {
                graph_failed |= observe_graph_join(
                    Some(joined),
                    &mut first_error,
                    &self.cancel,
                    &stop_all,
                    &stop_queuing,
                );
            }
            if graph_failed {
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

            // Reserve a graph slot before pulling. For users this is the
            // session cap (so a capped run never consumes a graph it cannot
            // start); for other profiles it is an admission/memory bound.
            let graph_permit = tokio::select! {
                p = graph_sem.clone().acquire_owned() => match p {
                    Ok(p) => p,
                    Err(_) => break,
                },
                _ = self.cancel.cancelled() => break,
            };
            if stop_queuing.load(Ordering::SeqCst) || stop_all.load(Ordering::SeqCst) {
                break;
            }

            let gen_started = Instant::now();
            let graph = match next_graph() {
                Ok(Some(graph)) => graph,
                Ok(None) => {
                    debug!("data source exhausted");
                    break;
                }
                Err(error) => {
                    // Drain in-flight work, then fail the strategy rather than
                    // reporting a completed run over a broken dataset.
                    first_error.get_or_insert(error);
                    stop_queuing.store(true, Ordering::SeqCst);
                    break;
                }
            };
            self.generation_delays
                .lock()
                .push(gen_started.elapsed().as_secs_f64());

            // Open-loop rates advance once per request node inside the graph.
            // Replay does not sleep here. A later root in file order must not
            // block a following conversation that is already due. Each node
            // waits for its own send time inside the graph task.
            let graph_start = match self.arrival {
                ArrivalPlan::ClosedLoop {
                    permits,
                    rampup_duration,
                } => {
                    let index = request_index.fetch_add(1, Ordering::SeqCst) + 1;
                    let offset = permits
                        .and_then(|n| closed_loop_ramp(index, n, rampup_duration, self.ramp_scope));
                    match self.ramp_scope {
                        // Users: only the session's designated root is ramped;
                        // every other node targets the benchmark start.
                        RampScope::Sessions => GraphStart::Root {
                            base: bench_start,
                            root: bench_start + offset.unwrap_or(0.0),
                        },
                        RampScope::Requests => {
                            GraphStart::Uniform(offset.map(|o| bench_start + o).unwrap_or_else(now))
                        }
                    }
                }
                ArrivalPlan::OpenLoop { .. } | ArrivalPlan::Scheduled { .. } => {
                    GraphStart::Uniform(now())
                }
            };
            if let Some(target) = graph_start.dispatch_target() {
                let wait = target - now();
                if wait > 0.0 {
                    tokio::select! {
                        _ = self.cancel.cancelled() => break,
                        _ = tokio::time::sleep(duration_from_secs(wait)) => {}
                    }
                }
            }
            if stop_queuing.load(Ordering::SeqCst) || stop_all.load(Ordering::SeqCst) {
                break;
            }

            let backend = Arc::clone(&self.backend);
            let constraints = Arc::clone(&self.constraints);
            let results_tx = results_tx.clone();
            let stop_all_task = Arc::clone(&stop_all);
            let stop_queuing_c = Arc::clone(&stop_queuing);
            let cancel = self.cancel.child_token();
            let processing = Arc::clone(&processing_requests);
            let request_sem_task = Arc::clone(&request_sem);
            let arrival = self.arrival;
            let open_clock = open_clock.clone();
            let history_reasoning = self.history_reasoning.clone();
            let graph_id = graph.graph_id.clone();

            join_set.spawn(async move {
                // users: session slot; other profiles: graph admission slot.
                // Both are held until the whole conversation finishes.
                let _graph_permit = graph_permit;
                let result = AssertUnwindSafe(execute_graph(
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
                    request_sem_task,
                    graph_start,
                    bench_start,
                    open_clock,
                    history_reasoning,
                ))
                .catch_unwind()
                .await;
                match result {
                    Ok(result) => result,
                    Err(payload) => Err(SchedulerError::GraphPanic {
                        graph: graph_id,
                        message: panic_message(payload),
                    }),
                }
            });

            if stop_all.load(Ordering::SeqCst) {
                break;
            }
            // Let a root that is already due send before the next graph is cloned.
            if matches!(self.arrival, ArrivalPlan::Scheduled { .. }) {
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
        while let Some(joined) = join_set.join_next().await {
            // A failed graph invalidates the run: stop admitting, cancel the
            // remaining graphs, and keep draining so cleanup completes.
            let _ = observe_graph_join(
                Some(joined),
                &mut first_error,
                &self.cancel,
                &stop_all,
                &stop_queuing,
            );
        }

        // Stop the constraint checker and loop-lag probe before returning so the
        // sample vectors are complete and neither task outlives this strategy.
        checker_stop.cancel();
        if let Err(source) = lag_probe.await {
            first_error.get_or_insert(SchedulerError::MonitorTask(source));
        }
        if let Err(source) = checker.await {
            first_error.get_or_insert(SchedulerError::MonitorTask(source));
        }

        if let Some(error) = first_error {
            return Err(error);
        }

        Ok(if self.constraints.triggered_stop_all_scope() {
            StrategyStopReason::ConstraintAll
        } else if self.cancel.is_cancelled() && !stop_all.load(Ordering::SeqCst) {
            // External cancel (e.g. ctrl-c) without a constraint StopAll.
            StrategyStopReason::Cancelled
        } else {
            StrategyStopReason::Completed
        })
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

/// Record a finished conversation-graph task.
///
/// Returns `true` when the task failed and admission must stop; the caller
/// keeps draining so cleanup completes. Mirrors [`observe_node_join`] at the
/// graph level.
fn observe_graph_join(
    joined: Option<Result<Result<(), SchedulerError>, tokio::task::JoinError>>,
    first_error: &mut Option<SchedulerError>,
    cancel: &CancellationToken,
    stop_all: &AtomicBool,
    stop_queuing: &AtomicBool,
) -> bool {
    let Some(joined) = joined else {
        return false;
    };
    let error = match joined {
        Ok(Ok(())) => None,
        Ok(Err(error)) => Some(error),
        Err(source) => Some(SchedulerError::GraphTask(source)),
    };
    let Some(error) = error else {
        return false;
    };
    first_error.get_or_insert(error);
    cancel.cancel();
    stop_queuing.store(true, Ordering::SeqCst);
    stop_all.store(true, Ordering::SeqCst);
    true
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
    request_sem: Arc<Semaphore>,
    graph_start: GraphStart,
    bench_start: f64,
    open_clock: Option<Arc<OpenLoopClock>>,
    history_reasoning: MultiturnReasoning,
) -> Result<(), SchedulerError> {
    let ramp_root = ramp_root(&graph);
    let graph_id = graph.graph_id.clone();
    // Idle-gap completions belong to this execution instance only, keyed by
    // node id. Graph copies therefore cannot cross-link and no global cleanup
    // or instance key is needed.
    let completions: Arc<Mutex<HashMap<String, TraceCompletion>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let state = Arc::new(Mutex::new(DAGExecutionState::with_requeue_delay(
        graph,
        arrival.uses_dataset_requeue_delay(),
    )?));
    let mut tasks = tokio::task::JoinSet::new();
    let mut first_error: Option<SchedulerError> = None;

    // Claim/drain invariant: only this loop claims unclaimed ready nodes.
    // In-flight tasks own their node until `mark_completed`. `stop_queuing`
    // drains without cancelling; `stop_all`/cancellation aborts the graph.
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
            observe_node_join(
                tasks.join_next().await,
                &graph_id,
                &mut first_error,
                &state,
                &cancel,
            );
            continue;
        }

        let next = { state.lock().next_node_ready_at() };
        let Some((node_id, ready_at)) = next else {
            if tasks.is_empty() {
                break;
            }
            observe_node_join(
                tasks.join_next().await,
                &graph_id,
                &mut first_error,
                &state,
                &cancel,
            );
            continue;
        };

        let wait = ready_at - now();
        if wait > 0.0 {
            tokio::select! {
                _ = cancel.cancelled() => {
                    state.lock().abort();
                    break;
                }
                // A time-gated node can coexist with in-flight work. If a task
                // finishes early and unblocks a child, wake immediately instead
                // of sleeping until an unrelated node's timer.
                joined = tasks.join_next(), if !tasks.is_empty() => {
                    observe_node_join(
                        joined,
                        &graph_id,
                        &mut first_error,
                        &state,
                        &cancel,
                    );
                    continue;
                }
                _ = tokio::time::sleep(duration_from_secs(wait)) => {}
            }
        }

        // Reserve a request slot only once this node is actually ready, so a
        // think-time gate never strands a slot that another graph could use.
        let request_permit = tokio::select! {
            p = request_sem.clone().acquire_owned() => match p {
                Ok(p) => p,
                Err(_) => {
                    state.lock().abort();
                    break;
                }
            },
            _ = cancel.cancelled() => {
                state.lock().abort();
                break;
            }
        };
        if stop_all.load(Ordering::SeqCst) || cancel.is_cancelled() {
            state.lock().abort();
            break;
        }
        // Queuing stopped while we waited for a slot: go back to the top,
        // which drains in-flight node tasks instead of cancelling them.
        if stop_queuing.load(Ordering::SeqCst) {
            continue;
        }

        // Include this request in the concurrent count before constraint hooks.
        let concurrent = processing_requests.fetch_add(1, Ordering::SeqCst) + 1;
        let mut in_flight = InFlightGuard::hold(Arc::clone(&processing_requests));
        let ctx = ConstraintStartCtx {
            concurrent_requests: concurrent,
            elapsed_secs: strategy_start.elapsed().as_secs_f64(),
        };

        // Each turn/node counts as one request for max_requests. The limit-th
        // reservation executes and closes queuing; reservations that lose the
        // race are dropped before this node is claimed or dispatched.
        let created_update = constraints.on_created(&ctx);
        apply_update(created_update, &stop_all, &stop_queuing, &cancel);
        if !created_update.admitted {
            // The stop flags were just applied; the loop top drains in-flight
            // node tasks instead of dispatching this node.
            continue;
        }
        if stop_all.load(Ordering::SeqCst) {
            state.lock().abort();
            break;
        }

        {
            let mut guard = state.lock();
            if guard.claim_node(&node_id).is_err() {
                continue;
            }
        }

        let backend = Arc::clone(&backend);
        let state_c = Arc::clone(&state);
        let results_tx = results_tx.clone();
        let cancel_c = cancel.child_token();
        let constraints_c = Arc::clone(&constraints);
        let stop_all_c = Arc::clone(&stop_all);
        let stop_queuing_c = Arc::clone(&stop_queuing);
        let completions_c = Arc::clone(&completions);
        let history_reasoning = history_reasoning.clone();
        // Take the open-loop slot when the node is claimed, not when the
        // graph was admitted, so later turns cannot share the first request's time.
        let open_target = open_clock.as_ref().map(|clock| clock.next_target());
        // Users ramps only the first topological root of the conversation;
        // sibling roots and follow-up turns target the benchmark start.
        let node_target = graph_start.node_target(ramp_root.as_deref() == Some(node_id.as_str()));
        let node_id_c = node_id.clone();
        let graph_id_c = graph_id.clone();

        tasks.spawn(async move {
            let result = AssertUnwindSafe(async move {
                let _permit = request_permit;
                let (request, history, mut info) = {
                    let guard = state_c.lock();
                    // `claim_node` just confirmed `node_id` is in the graph, and
                    // `graph.nodes` never changes after construction.
                    let Some(node) = guard.graph().nodes.get(&node_id) else {
                        warn!(node = %node_id, "claimed node missing from the graph");
                        return;
                    };
                    let request = node.request.clone();
                    let history = guard.assemble_history_with(&node_id, &history_reasoning);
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
                    node_target
                };
                info.timings.targeted_start = Some(target);
                let wait = target - now();
                if wait > 0.0 {
                    tokio::select! {
                        _ = cancel_c.cancelled() => {
                            state_c.lock().abort();
                            return;
                        }
                        _ = tokio::time::sleep(duration_from_secs(wait)) => {}
                    }
                }

                // Keep the prepared metadata so an Err from `resolve` can still
                // attribute the request (ids, settings, timings) in the report.
                let info_for_error = info.clone();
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

                // Deferred audio work runs once per response, after the network
                // stream ends, and before DAG history clones the response.
                let outcome = match outcome {
                    Ok(mut outcome) => {
                        if let Some(capture) = outcome.response.audio_capture.take() {
                            let timings = outcome.info.timings.clone();
                            let expected_complete = outcome.info.status == RequestStatus::Completed;
                            let measured_seconds = outcome.response.output_metrics.audio_seconds;
                            match tokio::task::spawn_blocking(move || {
                                guidellm_backend::finalize_audio(
                                    capture,
                                    &timings,
                                    expected_complete,
                                    measured_seconds,
                                )
                            })
                            .await
                            {
                                Ok(Ok(mut audio)) => {
                                    let has_text = outcome.response.text.is_some()
                                        || outcome.response.reasoning_text.is_some()
                                        || outcome.response.tool_calls.is_some();
                                    audio.audio_only = !audio.media.is_empty() && !has_text;
                                    if outcome.response.text.is_none() {
                                        if let Some(text) = audio.transcript_text.clone() {
                                            outcome.response.text = Some(text);
                                        }
                                    }
                                    if !audio.media.is_empty() {
                                        outcome.response.output_media = Some(audio.media.clone());
                                    }
                                    outcome.response.audio = Some(audio);
                                }
                                Ok(Err(err)) => {
                                    outcome.info.status = RequestStatus::Errored;
                                    outcome.info.error = Some(err.to_string());
                                }
                                Err(err) => {
                                    outcome.info.status = RequestStatus::Errored;
                                    outcome.info.error =
                                        Some(format!("audio finalizer failed: {err}"));
                                }
                            }
                        }
                        Ok(outcome)
                    }
                    Err(err) => Err(err),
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
                            guard.mark_completed(&node_id, &request, Some(&response));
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
                        let mut info = info_for_error;
                        // A cancellation can surface as an Err; it must not be
                        // counted as a backend error or flip the stop reason.
                        if cancel_c.is_cancelled() {
                            info.status = RequestStatus::Cancelled;
                            info.error = None;
                        } else {
                            info.status = RequestStatus::Errored;
                            info.error = Some(e.to_string());
                        }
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

                in_flight.release();
                apply_update(
                    constraints_c.on_processed(&info),
                    &stop_all_c,
                    &stop_queuing_c,
                    &cancel_c,
                );
            })
            .catch_unwind()
            .await;
            match result {
                Ok(()) => Ok(()),
                Err(payload) => Err(SchedulerError::NodePanic {
                    graph: graph_id_c,
                    node: node_id_c,
                    message: panic_message(payload),
                }),
            }
        });
    }

    while let Some(joined) = tasks.join_next().await {
        observe_node_join(Some(joined), &graph_id, &mut first_error, &state, &cancel);
    }
    if let Some(error) = first_error {
        return Err(error);
    }
    Ok(())
}

/// Record a node task's failure, abort the graph, and cancel its local token.
fn observe_node_join(
    joined: Option<Result<Result<(), SchedulerError>, tokio::task::JoinError>>,
    graph: &str,
    first_error: &mut Option<SchedulerError>,
    state: &Mutex<DAGExecutionState>,
    cancel: &CancellationToken,
) {
    let Some(joined) = joined else {
        return;
    };
    let error = match joined {
        Ok(Ok(())) => None,
        Ok(Err(error)) => Some(error),
        Err(source) => Some(SchedulerError::NodeTask {
            graph: graph.to_string(),
            source,
        }),
    };
    if let Some(error) = error {
        first_error.get_or_insert(error);
        state.lock().abort();
        cancel.cancel();
    }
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

/// Target absolute start time for one node of a trace-replay graph. For
/// `Timestamp` mode this is just `bench_start + time_scale * relative_timestamp`.
/// For `IdleGap` mode, it's anchored on when each parent actually finished
/// plus the recorded idle gap, so delays propagate down the conversation
/// instead of replaying the original absolute schedule.
fn scheduled_target(
    arrival: &ArrivalPlan,
    bench_start: f64,
    info: &guidellm_schemas::RequestInfo,
    completions: &Mutex<HashMap<String, TraceCompletion>>,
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
    let recorded = completions.lock();
    let mut target = absolute;
    for parent_id in &info.parent_node_ids {
        let Some(parent) = recorded.get(parent_id) else {
            target = target.max(absolute);
            continue;
        };
        let idle = if let Some(think) = info.settings.think_time {
            think.max(0.0)
        } else {
            let Some(child_ts) = info.settings.relative_timestamp else {
                target = target.max(absolute);
                continue;
            };
            let Some(parent_ts) = parent.relative_timestamp else {
                target = target.max(absolute);
                continue;
            };
            (child_ts - parent_ts - parent.duration).max(0.0)
        };
        target = target.max(parent.actual_end + time_scale * idle);
    }
    target
}

/// Record a finished trace node's actual completion time (idle-gap mode only)
/// so its children's [`scheduled_target`] can anchor on it.
fn record_trace_completion(
    arrival: &ArrivalPlan,
    completions: &Mutex<HashMap<String, TraceCompletion>>,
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
    completions.lock().insert(
        node_id,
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

    /// Only trace replay opts out of the dataset requeue-delay gate.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn arrival_plan_uses_dataset_requeue_delay_except_replay() {
        let scheduled = ArrivalPlan::Scheduled {
            time_scale: 1.0,
            schedule_turn: ScheduleTurn::IdleGap,
        };
        assert!(!scheduled.uses_dataset_requeue_delay());
        assert!(ArrivalPlan::ClosedLoop {
            permits: Some(1),
            rampup_duration: 0.0,
        }
        .uses_dataset_requeue_delay());
        assert!(ArrivalPlan::OpenLoop {
            rate: 1.0,
            poisson: false,
            max_concurrency: None,
            rampup_duration: 0.0,
            seed: 0,
        }
        .uses_dataset_requeue_delay());
    }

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
            "parent".into(),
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
            "parent".into(),
            TraceCompletion {
                relative_timestamp: Some(4.0),
                duration: 1.0,
                actual_end: 100.0,
            },
        )]));
        let target = scheduled_target(&plan, 50.0, &info, &completions);
        assert!((target - 100.25).abs() < 1e-9);
    }

    /// Loop-lag samples subtract timer resolution and clamp at zero.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn loop_lag_subtracts_timer_resolution() {
        assert_eq!(
            corrected_loop_lag(Duration::from_millis(100), Duration::from_millis(100)),
            0.0
        );
        let lag = corrected_loop_lag(Duration::from_millis(105), Duration::from_millis(100));
        assert!((lag - 0.004).abs() < 1e-9, "{lag}");
    }

    /// Exponential intervals are positive and average to the configured mean.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn exponential_interval_produces_positive_delays() {
        let mut interval = ExponentialInterval::new(42);
        let mut total = 0.0;
        for _ in 0..1000 {
            let delay = interval.next().as_secs_f64();
            assert!(delay > 0.0);
            total += delay;
        }
        assert!((total / 1000.0 - LOOP_LAG_INTERVAL_SEC).abs() < 0.02);
    }
}

#[cfg(test)]
mod safety_tests {
    use super::*;

    /// Unrepresentable float delays become far-future sleeps, never panics.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn duration_from_secs_never_panics() {
        assert_eq!(duration_from_secs(-1.0), Duration::ZERO);
        assert_eq!(duration_from_secs(f64::NAN), Duration::ZERO);
        assert_eq!(duration_from_secs(1e30), Duration::MAX);
        assert_eq!(duration_from_secs(2.5), Duration::from_secs_f64(2.5));
    }

    /// Oversized permit counts clamp to the Tokio semaphore maximum instead of
    /// panicking or truncating to zero on 32-bit targets.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn permits_clamp_to_semaphore_max() {
        let closed = ArrivalPlan::ClosedLoop {
            permits: Some(u64::MAX),
            rampup_duration: 0.0,
        };
        assert_eq!(closed.permits(), Semaphore::MAX_PERMITS);
        let open = ArrivalPlan::OpenLoop {
            rate: 1.0,
            poisson: false,
            max_concurrency: Some(u64::MAX),
            rampup_duration: 0.0,
            seed: 0,
        };
        assert_eq!(open.permits(), Semaphore::MAX_PERMITS);
        let zero = ArrivalPlan::ClosedLoop {
            permits: Some(0),
            rampup_duration: 0.0,
        };
        assert_eq!(zero.permits(), 1);
    }
}
