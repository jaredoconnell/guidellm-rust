//! Single-process Tokio scheduler for sync/concurrent profiles.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use guidellm_backend::Backend;
use guidellm_config::{ConstraintArgs, ProfileArgs};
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

pub struct StrategyConfig {
    pub streams: u64,
    pub strategy_index: usize,
    pub warmup: Option<f64>,
    pub cooldown: Option<f64>,
}

impl StrategyConfig {
    pub fn from_profile(profile: &ProfileArgs, index: usize) -> Self {
        let streams = match profile {
            ProfileArgs::Synchronous { .. } => 1,
            ProfileArgs::Concurrent { streams, .. } => streams[index.min(streams.len() - 1)],
        };
        Self {
            streams,
            strategy_index: index,
            warmup: profile.warmup(),
            cooldown: profile.cooldown(),
        }
    }
}

pub struct Scheduler {
    backend: Arc<dyn Backend>,
    constraints: Arc<CompositeConstraint>,
    streams: u64,
    cancel: CancellationToken,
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
            cancel: parent_cancel,
        }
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
        let semaphore = Arc::new(Semaphore::new(self.streams as usize));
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

            let graph = {
                let mut guard = next_graph.lock();
                (guard)()
            };
            let Some(graph) = graph else {
                debug!("data source exhausted");
                break;
            };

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
            info.timings.targeted_start = info.timings.targeted_start.or(info.timings.queued);

            let outcome = backend
                .resolve(&request, info, &history, cancel_c.clone())
                .await;

            let info = match outcome {
                Ok(outcome) => {
                    let mut info = outcome.info;
                    info.timings.finalized = Some(now());
                    let response = outcome.response;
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
