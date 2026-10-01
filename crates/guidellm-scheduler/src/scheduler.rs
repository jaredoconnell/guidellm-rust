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
    /// Sync/concurrent: the target is the dequeue time. Delay metrics stay null.
    ClosedLoop,
    /// Trace replay: targets come from relative timestamps.
    Scheduled {
        time_scale: f64,
        schedule_turn: ScheduleTurn,
    },
}

impl ArrivalPlan {
    pub fn defines_arrival_schedule(self) -> bool {
        matches!(self, Self::Scheduled { .. })
    }
}

pub struct StrategyConfig {
    pub streams: u64,
    pub strategy_index: usize,
    pub warmup: guidellm_config::TransientPhaseConfig,
    pub cooldown: guidellm_config::TransientPhaseConfig,
    pub arrival: ArrivalPlan,
}

impl StrategyConfig {
    pub fn from_profile(profile: &ProfileArgs, index: usize) -> Self {
        let (streams, arrival) = match profile {
            ProfileArgs::Synchronous { .. } => (1, ArrivalPlan::ClosedLoop),
            ProfileArgs::Concurrent { streams, .. } => (
                streams[index.min(streams.len() - 1)],
                ArrivalPlan::ClosedLoop,
            ),
            ProfileArgs::Replay {
                time_scale,
                schedule_turn,
            } => (
                1,
                ArrivalPlan::Scheduled {
                    time_scale: *time_scale,
                    schedule_turn: *schedule_turn,
                },
            ),
        };
        Self {
            streams,
            strategy_index: index,
            warmup: profile.warmup(),
            cooldown: profile.cooldown(),
            arrival,
        }
    }
}

#[derive(Clone)]
struct TraceCompletion {
    relative_timestamp: Option<f64>,
    duration: f64,
    actual_end: f64,
}

pub struct Scheduler {
    backend: Arc<dyn Backend>,
    constraints: Arc<CompositeConstraint>,
    streams: u64,
    arrival: ArrivalPlan,
    cancel: CancellationToken,
    generation_delays: Arc<Mutex<Vec<f64>>>,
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
            streams: strategy.streams,
            arrival: strategy.arrival,
            cancel: parent_cancel,
            generation_delays: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// One sample per conversation: time to materialize the next graph.
    pub fn generation_delays(&self) -> Vec<f64> {
        self.generation_delays.lock().clone()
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
        let permits = match self.arrival {
            ArrivalPlan::ClosedLoop => self.streams.max(1) as usize,
            // Replay sessions overlap. The stream count is not a concurrency cap.
            ArrivalPlan::Scheduled { .. } => 1_000_000,
        };
        let semaphore = Arc::new(Semaphore::new(permits));
        let completions: Arc<Mutex<HashMap<(String, String), TraceCompletion>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let bench_start = now();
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
                    completions,
                )
                .await;
            });

            if stop_all.load(Ordering::SeqCst) {
                break;
            }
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
    completions: Arc<Mutex<HashMap<(String, String), TraceCompletion>>>,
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

        let permit = branch_sem.clone().acquire_owned().await.unwrap();
        let backend = Arc::clone(&backend);
        let state_c = Arc::clone(&state);
        let results_tx = results_tx.clone();
        let cancel_c = cancel.child_token();
        let constraints_c = Arc::clone(&constraints);
        let stop_all_c = Arc::clone(&stop_all);
        let stop_queuing_c = Arc::clone(&stop_queuing);
        let processing_c = Arc::clone(&processing_requests);
        let completions_c = Arc::clone(&completions);

        tasks.spawn(async move {
            let _permit = permit;
            let (request, history, mut info) = {
                let guard = state_c.lock();
                let node = guard.graph().nodes.get(&node_id).unwrap();
                let request = node.request.clone();
                let history = guard.assemble_history(&node_id);
                let mut info = guard
                    .graph()
                    .request_infos
                    .get(&node_id)
                    .cloned()
                    .unwrap_or_else(|| guidellm_schemas::RequestInfo::new_for_node(&node_id));
                info.conversation_id = Some(guard.graph().graph_id.clone());
                info.node_id = Some(node_id.clone());
                info.agent_id = Some(node.agent_id.clone());
                info.history_len = history.len() as u64;
                info.turn_index = guard.compute_turn_index(&node_id);
                info.scheduler_start_time = now();
                (request, history, info)
            };
            info.timings.queued = Some(now());
            info.timings.dequeued = Some(now());
            info.timings.scheduled_at = Some(now());
            let target = scheduled_target(&arrival, bench_start, &info, &completions_c);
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
                        if info.status == RequestStatus::Errored {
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
        let Some(child_ts) = info.settings.relative_timestamp else {
            targets.push(absolute);
            continue;
        };
        let Some(parent_ts) = parent.relative_timestamp else {
            targets.push(absolute);
            continue;
        };
        let gap = child_ts - parent_ts - parent.duration;
        targets.push(parent.actual_end + time_scale * gap.max(0.0));
    }
    targets.into_iter().reduce(f64::max).unwrap_or(absolute)
}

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
}
