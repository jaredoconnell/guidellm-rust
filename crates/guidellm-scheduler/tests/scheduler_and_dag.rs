//! Scheduler stop reasons and DAG delay / turn index.

use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use guidellm_backend::{Backend, BackendError, HistoryMessage, ResolveOutcome, ScriptedBackend};

use guidellm_config::{
    ConstraintArgs, ConstraintValue, OverSaturationMode, ProfileArgs, ScheduleTurn, StoppingScope,
    UsersProfileArgs,
};
use guidellm_scheduler::{
    closed_loop_ramp, ArrivalPlan, DAGExecutionState, GraphStart, RampScope, Scheduler,
    SchedulerError, StrategyConfig, StrategyStopReason,
};
use guidellm_schemas::{
    ConversationEdge, ConversationGraph, ConversationNode, GenerationRequest, GenerationResponse,
    HistoryContext, RequestInfo, RequestResult, RequestSettings, RequestStatus,
};
use indexmap::IndexMap;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn one_node() -> ConversationGraph {
    let mut nodes = IndexMap::new();
    nodes.insert(
        "n".into(),
        ConversationNode {
            node_id: "n".into(),
            agent_id: "default".into(),
            request: GenerationRequest::new("hi", 2, Some(2)),
            settings: RequestSettings::default(),
        },
    );
    ConversationGraph {
        graph_id: "g".into(),
        nodes,
        edges: vec![],
        request_infos: IndexMap::new(),
    }
}

/// max_requests completes exactly `count` single-node graphs.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn max_requests_exact_count() {
    let backend = Arc::new(ScriptedBackend::default());
    let constraints = vec![ConstraintArgs::MaxRequests {
        count: Some(ConstraintValue::Scalar(3)),
        stopping_scope: StoppingScope::Current,
    }];
    let strategy = StrategyConfig {
        kind: "synchronous".into(),
        streams: 1,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::ClosedLoop {
            permits: Some(1),
            rampup_duration: 0.0,
        },
    };
    let scheduler = Scheduler::new(backend, &constraints, &strategy, CancellationToken::new());
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut n = 0u32;
    let reason = scheduler
        .run(
            move || {
                n += 1;
                if n > 20 {
                    Ok(None)
                } else {
                    Ok(Some(one_node()))
                }
            },
            tx,
        )
        .await
        .expect("run");
    assert_eq!(reason, StrategyStopReason::Completed);
    let mut got = 0;
    while rx.try_recv().is_ok() {
        got += 1;
    }
    assert_eq!(got, 3);
}

/// A backend that counts dispatched resolves, so tests can assert exact
/// dispatch counts independently of report bucketing.
struct DispatchCountingBackend {
    calls: AtomicUsize,
    inner: ScriptedBackend,
}

#[async_trait]
impl Backend for DispatchCountingBackend {
    async fn process_startup(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn process_shutdown(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn validate(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn default_model(&self) -> Option<String> {
        self.inner.default_model()
    }

    async fn resolve(
        &self,
        request: &GenerationRequest,
        info: RequestInfo,
        history: &[HistoryMessage],
        cancel: CancellationToken,
    ) -> Result<ResolveOutcome, BackendError> {
        self.calls.fetch_add(1, AtomicOrdering::SeqCst);
        self.inner.resolve(request, info, history, cancel).await
    }
}

/// Concurrent graph admission must dispatch exactly `max_requests` nodes.
///
/// Monitor-only saturation constraints precede the request budget so the
/// constraint-hook window is wide enough for concurrent graph tasks to race on
/// admission; a real run can place several constraints ahead of `max_requests`
/// in the same way.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn max_requests_is_strict_with_concurrent_graphs() {
    const LIMIT: u64 = 2;
    const STREAMS: u64 = 64;
    const RUNS: usize = 10;
    const NOISE_CONSTRAINTS: usize = 32;

    for _ in 0..RUNS {
        let backend = Arc::new(DispatchCountingBackend {
            calls: AtomicUsize::new(0),
            inner: ScriptedBackend::default(),
        });
        let mut constraints: Vec<ConstraintArgs> = (0..NOISE_CONSTRAINTS)
            .map(|_| ConstraintArgs::OverSaturation {
                mode: OverSaturationMode::Monitor,
                min_seconds: 30.0,
                max_window_seconds: 120.0,
                moe_threshold: 2.0,
                minimum_ttft: 1.0,
                maximum_window_ratio: 0.7,
                minimum_window_size: 50,
                confidence: 0.95,
                stopping_scope: StoppingScope::Current,
            })
            .collect();
        constraints.push(ConstraintArgs::MaxRequests {
            count: Some(ConstraintValue::Scalar(LIMIT)),
            stopping_scope: StoppingScope::Current,
        });
        let strategy = StrategyConfig {
            kind: "concurrent".into(),
            streams: STREAMS,
            strategy_index: 0,
            warmup: Default::default(),
            cooldown: Default::default(),
            session_limit: None,
            ramp_scope: RampScope::Requests,
            arrival: ArrivalPlan::ClosedLoop {
                permits: Some(STREAMS),
                rampup_duration: 0.0,
            },
        };
        let scheduler_backend: Arc<dyn Backend> = backend.clone();
        let scheduler = Scheduler::new(
            scheduler_backend,
            &constraints,
            &strategy,
            CancellationToken::new(),
        );
        let (tx, mut rx) = mpsc::unbounded_channel();
        let reason = scheduler
            .run(|| Ok(Some(one_node())), tx)
            .await
            .expect("run");

        assert_eq!(reason, StrategyStopReason::Completed);
        assert_eq!(
            backend.calls.load(AtomicOrdering::SeqCst),
            LIMIT as usize,
            "dispatched more than the max_requests budget"
        );
        let mut got = 0;
        while rx.try_recv().is_ok() {
            got += 1;
        }
        assert_eq!(got, LIMIT as usize);
    }
}

/// stopping_scope=all surfaces ConstraintAll.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn scope_all_stop_reason() {
    let backend = Arc::new(ScriptedBackend::default());
    let constraints = vec![ConstraintArgs::MaxRequests {
        count: Some(ConstraintValue::Scalar(1)),
        stopping_scope: StoppingScope::All,
    }];
    let strategy = StrategyConfig {
        kind: "synchronous".into(),
        streams: 1,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::ClosedLoop {
            permits: Some(1),
            rampup_duration: 0.0,
        },
    };
    let scheduler = Scheduler::new(backend, &constraints, &strategy, CancellationToken::new());
    let (tx, mut rx) = mpsc::unbounded_channel();
    let reason = scheduler
        .run(|| Ok(Some(one_node())), tx)
        .await
        .expect("run");
    assert_eq!(reason, StrategyStopReason::ConstraintAll);
    assert!(rx.try_recv().is_ok());
    let _ = ProfileArgs::Synchronous {
        warmup: Default::default(),
        cooldown: Default::default(),
        rampup_duration: None,
        min_prefetch: Default::default(),
    };
}

fn chain() -> ConversationGraph {
    let mut nodes = IndexMap::new();
    for (id, delay) in [("a", Some(60.0)), ("b", None)] {
        nodes.insert(
            id.into(),
            ConversationNode {
                node_id: id.into(),
                agent_id: "default".into(),
                request: GenerationRequest::new(id, 1, Some(1)),
                settings: RequestSettings {
                    requeue_delay: delay,
                    relative_timestamp: None,
                    trace_duration: None,
                    think_time: None,
                },
            },
        );
    }
    ConversationGraph {
        graph_id: "g".into(),
        nodes,
        edges: vec![ConversationEdge {
            source_node_id: "a".into(),
            target_node_id: "b".into(),
            history_context: HistoryContext::Full,
        }],
        request_infos: IndexMap::new(),
    }
}

/// Delay gates the child, turn index follows full edges, abort clears readiness.
///
/// ## WRITTEN BY AI ##
#[test]
fn delay_turn_index_and_abort() {
    let mut state = DAGExecutionState::new(chain()).expect("valid graph");
    assert_eq!(state.compute_turn_index("a"), 0);
    assert_eq!(state.compute_turn_index("b"), 1);
    let (ready, _) = state.next_node_ready_at().unwrap();
    assert_eq!(ready, "a");
    state.claim_node("a").unwrap();
    state.mark_completed("a", &GenerationRequest::new("a", 1, Some(1)), None);
    let (child, ready_at) = state.next_node_ready_at().unwrap();
    assert_eq!(child, "b");
    assert!(ready_at > 0.0);
    assert!(state.claim_node("b").is_err());
    state.abort();
    assert!(state.next_node_ready_at().is_none());
}

/// Disabling requeue gating makes children immediately ready.
///
/// ## WRITTEN BY AI ##
#[test]
fn dag_with_requeue_delay_disabled_ignores_parent_delay() {
    let mut state = DAGExecutionState::with_requeue_delay(chain(), false).expect("valid graph");
    state.claim_node("a").unwrap();
    state.mark_completed("a", &GenerationRequest::new("a", 1, Some(1)), None);
    let (child, ready_at) = state.next_node_ready_at().unwrap();
    assert_eq!(child, "b");
    assert!(ready_at <= unix_now() + 0.001, "ready_at={ready_at}");
    state.claim_node("b").unwrap();
}

/// Construction rejects dangling edge endpoints and cycles.
///
/// ## WRITTEN BY AI ##
#[test]
fn dag_construction_validates_the_graph() {
    let mut dangling = chain();
    dangling.edges.push(ConversationEdge {
        source_node_id: "a".into(),
        target_node_id: "missing".into(),
        history_context: HistoryContext::Last,
    });
    assert!(DAGExecutionState::new(dangling).is_err());

    let mut cycle = linear_chain(
        &["a", "b"],
        &[RequestSettings::default(), RequestSettings::default()],
    );
    cycle.edges.push(ConversationEdge {
        source_node_id: "b".into(),
        target_node_id: "a".into(),
        history_context: HistoryContext::Last,
    });
    assert!(DAGExecutionState::new(cycle).is_err());
}

fn linear_chain(ids: &[&str], settings: &[RequestSettings]) -> ConversationGraph {
    let mut nodes = IndexMap::new();
    let mut edges = Vec::new();
    for (index, id) in ids.iter().enumerate() {
        if index > 0 {
            edges.push(ConversationEdge {
                source_node_id: ids[index - 1].into(),
                target_node_id: (*id).into(),
                history_context: HistoryContext::Full,
            });
        }
        nodes.insert(
            (*id).into(),
            ConversationNode {
                node_id: (*id).into(),
                agent_id: "default".into(),
                request: GenerationRequest::new(*id, 1, Some(1)),
                settings: settings[index].clone(),
            },
        );
    }
    ConversationGraph {
        graph_id: ids[0].into(),
        nodes,
        edges,
        request_infos: IndexMap::new(),
    }
}

fn settings_at(timestamp: f64, think_time: Option<f64>) -> RequestSettings {
    RequestSettings {
        relative_timestamp: Some(timestamp),
        requeue_delay: None,
        trace_duration: None,
        think_time,
    }
}

/// Constant rate spaces every node of a chain, not only the first.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn constant_rate_paces_each_node() {
    let backend = Arc::new(ScriptedBackend::default());
    let strategy = StrategyConfig {
        kind: "constant".into(),
        streams: 0,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::OpenLoop {
            rate: 10.0,
            poisson: false,
            max_concurrency: None,
            rampup_duration: 0.0,
            seed: 1,
        },
    };
    let scheduler = Scheduler::new(backend, &[], &strategy, CancellationToken::new());
    let graph = linear_chain(
        &["a", "b", "c"],
        &[
            RequestSettings::default(),
            RequestSettings::default(),
            RequestSettings::default(),
        ],
    );
    let (tx, mut rx) = mpsc::unbounded_channel();
    let collect = tokio::spawn(async move {
        let mut marks = Vec::new();
        while rx.recv().await.is_some() {
            marks.push(Instant::now());
        }
        marks
    });
    let mut pending = Some(graph);
    let reason = scheduler
        .run(move || Ok(pending.take()), tx)
        .await
        .expect("run");
    assert_eq!(reason, StrategyStopReason::Completed);
    let marks = collect.await.unwrap();
    assert_eq!(marks.len(), 3);
    let gap_ab = marks[1].duration_since(marks[0]).as_secs_f64();
    let gap_bc = marks[2].duration_since(marks[1]).as_secs_f64();
    assert!(gap_ab >= 0.07, "gap_ab={gap_ab}");
    assert!(gap_bc >= 0.07, "gap_bc={gap_bc}");
}

/// A request at t=0.3 waits for that time. A following conversation at t=0
/// is sent without waiting for the 0.3s root.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn replay_waits_for_trace_time() {
    let backend = Arc::new(ScriptedBackend::default());
    let strategy = StrategyConfig {
        kind: "replay".into(),
        streams: 1,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::Scheduled {
            time_scale: 1.0,
            schedule_turn: ScheduleTurn::IdleGap,
        },
    };
    let scheduler = Scheduler::new(backend, &[], &strategy, CancellationToken::new());
    let early = linear_chain(&["early"], &[settings_at(0.0, None)]);
    let later = linear_chain(&["later"], &[settings_at(0.3, None)]);
    let again = linear_chain(&["again"], &[settings_at(0.0, None)]);
    let (tx, mut rx) = mpsc::unbounded_channel::<RequestResult>();
    let collect = tokio::spawn(async move {
        let mut marks = Vec::new();
        while let Some(result) = rx.recv().await {
            let id = result
                .info
                .node_id
                .clone()
                .unwrap_or_else(|| result.request.request_id.clone());
            marks.push((id, Instant::now()));
        }
        marks
    });
    let mut pending = vec![early, later, again].into_iter();
    let reason = scheduler
        .run(move || Ok(pending.next()), tx)
        .await
        .expect("run");
    assert_eq!(reason, StrategyStopReason::Completed);
    let marks = collect.await.unwrap();
    assert_eq!(marks.len(), 3);
    let at = |id: &str| {
        marks
            .iter()
            .find(|(node, _)| node == id)
            .map(|(_, mark)| *mark)
            .unwrap_or_else(|| panic!("missing {id}"))
    };
    let early_at = at("early");
    let later_at = at("later");
    let again_at = at("again");
    let to_later = later_at.duration_since(early_at).as_secs_f64();
    assert!(to_later >= 0.2, "to_later={to_later}");
    let to_again = again_at.saturating_duration_since(early_at).as_secs_f64();
    assert!(to_again < 0.2, "to_again={to_again}");
}

/// Replay computes its own timing, so a dataset requeue delay does not gate it.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn replay_profile_ignores_dataset_requeue_delay() {
    let backend = Arc::new(ScriptedBackend::default());
    let strategy = StrategyConfig {
        kind: "replay".into(),
        streams: 1,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::Scheduled {
            time_scale: 1.0,
            schedule_turn: ScheduleTurn::Timestamp,
        },
    };
    let scheduler = Scheduler::new(backend, &[], &strategy, CancellationToken::new());
    let mut parent = settings_at(0.0, None);
    parent.requeue_delay = Some(0.3);
    let child = settings_at(0.0, None);
    let graph = linear_chain(&["a", "b"], &[parent, child]);
    let (tx, mut rx) = mpsc::unbounded_channel::<RequestResult>();
    let collect = tokio::spawn(async move {
        let mut marks = Vec::new();
        while rx.recv().await.is_some() {
            marks.push(Instant::now());
        }
        marks
    });
    let mut pending = vec![graph].into_iter();
    let reason = tokio::time::timeout(
        Duration::from_secs(2),
        scheduler.run(move || Ok(pending.next()), tx),
    )
    .await
    .expect("replay must not wait out a 0.3s dataset delay")
    .expect("run");
    assert_eq!(reason, StrategyStopReason::Completed);
    let marks = collect.await.unwrap();
    assert_eq!(marks.len(), 2);
    let gap = marks[1].duration_since(marks[0]).as_secs_f64();
    assert!(gap < 0.2, "gap={gap}");
}

fn users_profile(users: Vec<u64>) -> ProfileArgs {
    ProfileArgs::Users(UsersProfileArgs {
        users,
        warmup: Default::default(),
        cooldown: Default::default(),
        rampup_duration: None,
        min_prefetch: Default::default(),
    })
}

/// The users strategy resolves to a session cap with a `users@N` label.
///
/// ## WRITTEN BY AI ##
#[test]
fn users_strategy_label_and_session_limit() {
    let strategy = StrategyConfig::from_profile(&users_profile(vec![8]), 0, 42);
    assert_eq!(strategy.kind, "users");
    assert_eq!(strategy.streams, 8);
    assert_eq!(strategy.label(), "users@8");
    assert_eq!(strategy.session_limit, Some(8));
    assert_eq!(strategy.ramp_scope, RampScope::Sessions);
    assert!(matches!(
        strategy.arrival,
        ArrivalPlan::ClosedLoop {
            permits: Some(8),
            ..
        }
    ));

    let concurrent = ProfileArgs::Concurrent {
        streams: vec![4],
        warmup: Default::default(),
        cooldown: Default::default(),
        rampup_duration: None,
        min_prefetch: Default::default(),
    };
    let concurrent = StrategyConfig::from_profile(&concurrent, 0, 42);
    assert_eq!(concurrent.label(), "concurrent@4");
    assert_eq!(concurrent.session_limit, None);
    assert_eq!(concurrent.ramp_scope, RampScope::Requests);
}

/// Users ramps the first `users` sessions, ending with the full duration.
///
/// ## WRITTEN BY AI ##
#[test]
fn users_ramp_includes_the_last_session() {
    assert_eq!(closed_loop_ramp(1, 4, 8.0, RampScope::Sessions), Some(2.0));
    assert_eq!(closed_loop_ramp(2, 4, 8.0, RampScope::Sessions), Some(4.0));
    assert_eq!(closed_loop_ramp(3, 4, 8.0, RampScope::Sessions), Some(6.0));
    assert_eq!(closed_loop_ramp(4, 4, 8.0, RampScope::Sessions), Some(8.0));
    assert_eq!(closed_loop_ramp(5, 4, 8.0, RampScope::Sessions), None);
    assert_eq!(closed_loop_ramp(1, 1, 8.0, RampScope::Sessions), Some(8.0));
    // Concurrent keeps Python's 1-based `< permits` boundary.
    assert_eq!(closed_loop_ramp(3, 4, 8.0, RampScope::Requests), Some(6.0));
    assert_eq!(closed_loop_ramp(4, 4, 8.0, RampScope::Requests), None);
}

/// Users think time is the dataset requeue_delay applied to the parent node.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn users_inter_turn_gap_uses_dataset_delay() {
    let backend = Arc::new(ScriptedBackend::default());
    let strategy = StrategyConfig::from_profile(&users_profile(vec![1]), 0, 42);
    let scheduler = Scheduler::new(backend, &[], &strategy, CancellationToken::new());
    let delay = RequestSettings {
        requeue_delay: Some(0.05),
        ..Default::default()
    };
    let graph = linear_chain(
        &["a", "b", "c"],
        &[delay.clone(), delay, RequestSettings::default()],
    );
    let (tx, mut rx) = mpsc::unbounded_channel();
    let collect = tokio::spawn(async move {
        let mut marks = Vec::new();
        while rx.recv().await.is_some() {
            marks.push(Instant::now());
        }
        marks
    });
    let mut pending = Some(graph);
    let reason = scheduler
        .run(move || Ok(pending.take()), tx)
        .await
        .expect("run");
    assert_eq!(reason, StrategyStopReason::Completed);
    let marks = collect.await.unwrap();
    assert_eq!(marks.len(), 3);
    let gap_ab = marks[1].duration_since(marks[0]).as_secs_f64();
    let gap_bc = marks[2].duration_since(marks[1]).as_secs_f64();
    assert!(gap_ab >= 0.04, "gap_ab={gap_ab}");
    assert!(gap_bc >= 0.04, "gap_bc={gap_bc}");
}

/// Backend that tracks how many resolves are in flight at once.
struct CountingBackend {
    in_flight: Arc<AtomicUsize>,
    max_in_flight: Arc<AtomicUsize>,
}

#[async_trait]
impl Backend for CountingBackend {
    async fn process_startup(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn process_shutdown(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn validate(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn default_model(&self) -> Option<String> {
        Some("counting".into())
    }

    async fn resolve(
        &self,
        _request: &GenerationRequest,
        mut info: RequestInfo,
        _history: &[HistoryMessage],
        cancel: CancellationToken,
    ) -> Result<ResolveOutcome, BackendError> {
        let current = self.in_flight.fetch_add(1, AtomicOrdering::SeqCst) + 1;
        self.max_in_flight
            .fetch_max(current, AtomicOrdering::SeqCst);
        let start = unix_now();
        tokio::select! {
            _ = cancel.cancelled() => {
                info.status = RequestStatus::Cancelled;
            }
            _ = tokio::time::sleep(Duration::from_millis(30)) => {
                info.status = RequestStatus::Completed;
                info.timings.resolve_start = Some(start);
                info.timings.request_start = Some(start);
                info.timings.request_end = Some(start + 0.03);
                info.timings.resolve_end = Some(start + 0.03);
            }
        }
        self.in_flight.fetch_sub(1, AtomicOrdering::SeqCst);
        Ok(ResolveOutcome {
            response: GenerationResponse {
                text: Some("ok".into()),
                ..Default::default()
            },
            info,
            request_args: None,
        })
    }
}

fn two_turn_chain(id: &str) -> ConversationGraph {
    linear_chain(
        &[id, "turn2"],
        &[RequestSettings::default(), RequestSettings::default()],
    )
}

/// At most N conversations are active at once for users=N (session slots).
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn users_session_slots_cap_active_graphs() {
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let backend = Arc::new(CountingBackend {
        in_flight: Arc::clone(&in_flight),
        max_in_flight: Arc::clone(&max_in_flight),
    });
    let strategy = StrategyConfig::from_profile(&users_profile(vec![2]), 0, 42);
    let scheduler = Scheduler::new(backend, &[], &strategy, CancellationToken::new());
    let (tx, mut rx) = mpsc::unbounded_channel();
    let collect = tokio::spawn(async move {
        let mut count = 0;
        while rx.recv().await.is_some() {
            count += 1;
        }
        count
    });
    let mut remaining = 6usize;
    let reason = scheduler
        .run(
            move || {
                if remaining == 0 {
                    Ok(None)
                } else {
                    remaining -= 1;
                    Ok(Some(two_turn_chain(&format!("g{remaining}"))))
                }
            },
            tx,
        )
        .await
        .expect("run");
    assert_eq!(reason, StrategyStopReason::Completed);
    let count = collect.await.unwrap();
    assert_eq!(count, 12);
    let max = max_in_flight.load(AtomicOrdering::SeqCst);
    assert_eq!(max, 2, "max in-flight requests was {max}, expected 2");
    assert_eq!(in_flight.load(AtomicOrdering::SeqCst), 0);
}

/// Backend that records when each request starts and ends, by conversation.
struct RecordingBackend {
    events: Arc<StdMutex<Vec<RecordedRequest>>>,
}

struct RecordedRequest {
    conversation: String,
    start: Instant,
    end: Instant,
}

#[async_trait]
impl Backend for RecordingBackend {
    async fn process_startup(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn process_shutdown(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn validate(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn default_model(&self) -> Option<String> {
        Some("recording".into())
    }

    async fn resolve(
        &self,
        _request: &GenerationRequest,
        mut info: RequestInfo,
        _history: &[HistoryMessage],
        _cancel: CancellationToken,
    ) -> Result<ResolveOutcome, BackendError> {
        let start = Instant::now();
        info.status = RequestStatus::Completed;
        let end = Instant::now();
        self.events
            .lock()
            .expect("recording backend lock")
            .push(RecordedRequest {
                conversation: info.conversation_id.clone().unwrap_or_default(),
                start,
                end,
            });
        Ok(ResolveOutcome {
            response: GenerationResponse::default(),
            info,
            request_args: None,
        })
    }
}

fn delayed_two_turn_chain(id: &str, delay: f64) -> ConversationGraph {
    linear_chain(
        &[id, "turn2"],
        &[
            RequestSettings {
                requeue_delay: Some(delay),
                ..Default::default()
            },
            RequestSettings::default(),
        ],
    )
}

fn branched_graph(id: &str) -> ConversationGraph {
    let mut nodes = IndexMap::new();
    for node in ["r0", "r1"] {
        nodes.insert(
            node.into(),
            ConversationNode {
                node_id: node.into(),
                agent_id: "default".into(),
                request: GenerationRequest::new(node, 1, Some(1)),
                settings: RequestSettings::default(),
            },
        );
    }
    ConversationGraph {
        graph_id: id.into(),
        nodes,
        edges: vec![],
        request_infos: IndexMap::new(),
    }
}

/// A graph where branch `a` delays its child for 2s while branch `b` is slow
/// but completes sooner, unblocking `c`.
fn stale_timer_graph() -> ConversationGraph {
    let settings = |requeue_delay: Option<f64>| RequestSettings {
        requeue_delay,
        ..Default::default()
    };
    let mut nodes = IndexMap::new();
    for (id, settings) in [
        ("r", settings(None)),
        ("a", settings(Some(2.0))),
        ("a2", settings(None)),
        ("b", settings(None)),
        ("c", settings(None)),
    ] {
        nodes.insert(
            id.into(),
            ConversationNode {
                node_id: id.into(),
                agent_id: "default".into(),
                request: GenerationRequest::new(id, 1, Some(1)),
                settings,
            },
        );
    }
    let edge = |source: &str, target: &str| ConversationEdge {
        source_node_id: source.into(),
        target_node_id: target.into(),
        history_context: HistoryContext::Full,
    };
    ConversationGraph {
        graph_id: "stale-timer".into(),
        nodes,
        edges: vec![
            edge("r", "a"),
            edge("r", "b"),
            edge("a", "a2"),
            edge("b", "c"),
        ],
        request_infos: IndexMap::new(),
    }
}

struct SlowBranchBackend {
    inner: ScriptedBackend,
    branch_delay: Duration,
}

#[async_trait]
impl Backend for SlowBranchBackend {
    async fn process_startup(&mut self) -> Result<(), BackendError> {
        self.inner.process_startup().await
    }

    async fn process_shutdown(&mut self) -> Result<(), BackendError> {
        self.inner.process_shutdown().await
    }

    async fn validate(&self) -> Result<(), BackendError> {
        self.inner.validate().await
    }

    fn default_model(&self) -> Option<String> {
        self.inner.default_model()
    }

    async fn resolve(
        &self,
        request: &GenerationRequest,
        info: RequestInfo,
        history: &[HistoryMessage],
        cancel: CancellationToken,
    ) -> Result<ResolveOutcome, BackendError> {
        if request.text.as_deref() == Some("b") {
            tokio::time::sleep(self.branch_delay).await;
        }
        self.inner.resolve(request, info, history, cancel).await
    }
}

/// A time-gated sibling must not delay a child unblocked by a faster branch.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn delayed_timer_does_not_block_unblocked_children() {
    let backend = Arc::new(SlowBranchBackend {
        inner: ScriptedBackend::default(),
        branch_delay: Duration::from_millis(200),
    });
    let strategy = StrategyConfig {
        kind: "concurrent".into(),
        streams: 2,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::ClosedLoop {
            permits: Some(2),
            rampup_duration: 0.0,
        },
    };
    let cancel = CancellationToken::new();
    let scheduler = Scheduler::new(backend, &[], &strategy, cancel.clone());
    let (tx, mut rx) = mpsc::unbounded_channel::<RequestResult>();
    let mut pending = vec![stale_timer_graph()].into_iter();
    let run = tokio::spawn(async move { scheduler.run(move || Ok(pending.next()), tx).await });

    let start = Instant::now();
    let saw_c = tokio::time::timeout(Duration::from_secs(3), async {
        while let Some(result) = rx.recv().await {
            if result.info.node_id.as_deref() == Some("c") {
                return true;
            }
        }
        false
    })
    .await
    .unwrap_or(false);
    let elapsed = start.elapsed();
    cancel.cancel();
    let _ = tokio::time::timeout(Duration::from_secs(2), run).await;

    assert!(saw_c, "child c never completed");
    assert!(
        elapsed < Duration::from_secs(1),
        "child c waited for the unrelated 2s timer: {elapsed:?}"
    );
}

async fn recorded_events(
    profile: ProfileArgs,
    graphs: Vec<ConversationGraph>,
) -> Vec<RecordedRequest> {
    let events = Arc::new(StdMutex::new(Vec::new()));
    let backend = Arc::new(RecordingBackend {
        events: Arc::clone(&events),
    });
    let strategy = StrategyConfig::from_profile(&profile, 0, 42);
    let scheduler = Scheduler::new(backend, &[], &strategy, CancellationToken::new());
    let (tx, mut rx) = mpsc::unbounded_channel();
    let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });
    let mut queue = graphs.into_iter();
    let reason = scheduler
        .run(move || Ok(queue.next()), tx)
        .await
        .expect("run");
    assert_eq!(reason, StrategyStopReason::Completed);
    drain.await.expect("drain results");
    let recorded = events.lock().expect("recording backend lock");
    recorded
        .iter()
        .map(|event| RecordedRequest {
            conversation: event.conversation.clone(),
            start: event.start,
            end: event.end,
        })
        .collect()
}

fn first_start(events: &[RecordedRequest], conversation: &str) -> Instant {
    events
        .iter()
        .filter(|event| event.conversation == conversation)
        .map(|event| event.start)
        .min()
        .expect("conversation start")
}

fn second_start(events: &[RecordedRequest], conversation: &str) -> Instant {
    let mut starts: Vec<Instant> = events
        .iter()
        .filter(|event| event.conversation == conversation)
        .map(|event| event.start)
        .collect();
    starts.sort();
    *starts.get(1).expect("conversation second start")
}

fn first_end(events: &[RecordedRequest], conversation: &str) -> Instant {
    events
        .iter()
        .filter(|event| event.conversation == conversation)
        .map(|event| event.end)
        .min()
        .expect("conversation end")
}

/// users holds the session slot across the think time; concurrent does not.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn users_session_blocks_new_conversation_during_delay() {
    let graphs = || {
        vec![
            delayed_two_turn_chain("a", 0.15),
            delayed_two_turn_chain("b", 0.15),
        ]
    };

    let users = recorded_events(users_profile(vec![1]), graphs()).await;
    let users_a_second = second_start(&users, "a");
    assert!(
        first_start(&users, "b") >= users_a_second,
        "users admitted b before a's session finished"
    );

    let concurrent = ProfileArgs::Concurrent {
        streams: vec![1],
        warmup: Default::default(),
        cooldown: Default::default(),
        rampup_duration: None,
        min_prefetch: Default::default(),
    };
    let concurrent = recorded_events(concurrent, graphs()).await;
    let concurrent_a_second = second_start(&concurrent, "a");
    assert!(
        first_start(&concurrent, "b") < concurrent_a_second,
        "concurrent did not admit b during a's think time"
    );
    let gap = second_start(&users, "a").saturating_duration_since(first_end(&users, "a"));
    assert!(gap.as_secs_f64() >= 0.12, "users delay gap was {gap:?}");
}

/// users request slots (not sessions) cap a branched conversation.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn users_request_cap_limits_branched_session() {
    async fn max_in_flight(users: u64) -> usize {
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let backend = Arc::new(CountingBackend {
            in_flight: Arc::clone(&in_flight),
            max_in_flight: Arc::clone(&max_in_flight),
        });
        let strategy = StrategyConfig::from_profile(&users_profile(vec![users]), 0, 42);
        let scheduler = Scheduler::new(backend, &[], &strategy, CancellationToken::new());
        let (tx, mut rx) = mpsc::unbounded_channel();
        let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });
        let mut pending = Some(branched_graph("branched"));
        let reason = scheduler
            .run(move || Ok(pending.take()), tx)
            .await
            .expect("run");
        assert_eq!(reason, StrategyStopReason::Completed);
        drain.await.expect("drain results");
        max_in_flight.load(AtomicOrdering::SeqCst)
    }

    assert_eq!(max_in_flight(1).await, 1);
    assert_eq!(max_in_flight(2).await, 2);
}

/// Only the designated root receives the ramp target.
///
/// ## WRITTEN BY AI ##
#[test]
fn graph_start_targets_only_the_ramp_root() {
    let start = GraphStart::Root {
        base: 100.0,
        root: 108.0,
    };
    assert_eq!(start.node_target(true), 108.0);
    assert_eq!(start.node_target(false), 100.0);
    assert_eq!(GraphStart::Uniform(50.0).node_target(true), 50.0);
    assert_eq!(GraphStart::Uniform(50.0).node_target(false), 50.0);
}

/// Runtime health samples are collected while a strategy runs.
///
/// ## WRITTEN BY AI ##
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn runtime_metrics_are_collected() {
    let backend = Arc::new(ScriptedBackend::default());
    let constraints = vec![ConstraintArgs::MaxRequests {
        count: Some(ConstraintValue::Scalar(6)),
        stopping_scope: StoppingScope::Current,
    }];
    let strategy = StrategyConfig {
        kind: "synchronous".into(),
        streams: 1,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::ClosedLoop {
            permits: Some(1),
            rampup_duration: 0.0,
        },
    };
    let scheduler = Scheduler::new(backend, &constraints, &strategy, CancellationToken::new());
    let (tx, _rx) = mpsc::unbounded_channel();
    let mut n = 0u32;
    let reason = scheduler
        .run(
            move || {
                n += 1;
                if n > 10 {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(30));
                Ok(Some(one_node()))
            },
            tx,
        )
        .await
        .expect("run");
    assert_eq!(reason, StrategyStopReason::Completed);

    let lags = scheduler.runtime_scheduling_lags();
    assert!(!lags.is_empty(), "expected constraint ticks");
    assert!(lags.iter().all(|lag| *lag >= 0.0));

    let busy = scheduler.runtime_worker_busy_ratios();
    assert!(!busy.is_empty(), "expected worker busy samples");
    assert!(busy.iter().all(|ratio| (0.0..=1.0).contains(ratio)));

    let queue = scheduler.runtime_global_queue_depths();
    assert!(!queue.is_empty(), "expected queue depth samples");
    assert!(queue.iter().all(|depth| *depth >= 0.0));
}

struct PanickingBackend;

#[async_trait]
impl Backend for PanickingBackend {
    async fn process_startup(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn process_shutdown(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    async fn validate(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn default_model(&self) -> Option<String> {
        Some("panic".into())
    }

    async fn resolve(
        &self,
        _request: &GenerationRequest,
        _info: RequestInfo,
        _history: &[HistoryMessage],
        _cancel: CancellationToken,
    ) -> Result<ResolveOutcome, BackendError> {
        panic!("backend exploded");
    }
}

/// A backend panic fails the strategy instead of reporting completion.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn node_panic_fails_the_run() {
    let strategy = StrategyConfig {
        kind: "synchronous".into(),
        streams: 1,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::ClosedLoop {
            permits: Some(1),
            rampup_duration: 0.0,
        },
    };
    let scheduler = Scheduler::new(
        Arc::new(PanickingBackend),
        &[],
        &strategy,
        CancellationToken::new(),
    );
    let (tx, _rx) = mpsc::unbounded_channel();
    let mut pending = Some(one_node());
    let result = tokio::time::timeout(
        Duration::from_secs(2),
        scheduler.run(move || Ok(pending.take()), tx),
    )
    .await
    .expect("a node panic must not hang the scheduler");
    match result {
        Err(SchedulerError::NodePanic {
            graph,
            node,
            message,
        }) => {
            assert_eq!(graph, "g");
            assert_eq!(node, "n");
            assert!(message.contains("backend exploded"), "{message}");
        }
        other => panic!("expected a node panic, got {other:?}"),
    }
}

/// A trace timestamp too large for a `Duration` no longer panics the node
/// task; the duration constraint cancels the far-future wait.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn far_future_trace_timestamp_does_not_panic() {
    let backend = Arc::new(ScriptedBackend::default());
    let constraints = vec![ConstraintArgs::MaxDuration {
        seconds: Some(ConstraintValue::Scalar(0.1)),
        stopping_scope: StoppingScope::Current,
    }];
    let strategy = StrategyConfig {
        kind: "replay".into(),
        streams: 1,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::Scheduled {
            time_scale: 1.0,
            schedule_turn: ScheduleTurn::Timestamp,
        },
    };
    let scheduler = Scheduler::new(backend, &constraints, &strategy, CancellationToken::new());
    let graph = linear_chain(&["far"], &[settings_at(1e30, None)]);
    let (tx, mut rx) = mpsc::unbounded_channel::<RequestResult>();
    let mut pending = Some(graph);
    let started = Instant::now();
    let result = scheduler.run(move || Ok(pending.take()), tx).await;
    assert!(result.is_ok(), "unexpected scheduler error: {result:?}");
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(rx.try_recv().is_err(), "far-future request must not run");
}

/// Completed graph tasks are drained during admission without losing results.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn many_short_graphs_keep_all_results() {
    const COUNT: usize = 2_000;
    let backend = Arc::new(ScriptedBackend::default());
    let constraints = vec![ConstraintArgs::MaxRequests {
        count: Some(ConstraintValue::Scalar(COUNT as u64)),
        stopping_scope: StoppingScope::Current,
    }];
    let strategy = StrategyConfig {
        kind: "synchronous".into(),
        streams: 4,
        strategy_index: 0,
        warmup: Default::default(),
        cooldown: Default::default(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::ClosedLoop {
            permits: Some(4),
            rampup_duration: 0.0,
        },
    };
    let scheduler = Scheduler::new(backend, &constraints, &strategy, CancellationToken::new());
    let mut graphs = Vec::with_capacity(COUNT);
    for _ in 0..COUNT {
        graphs.push(one_node());
    }
    let (tx, mut rx) = mpsc::unbounded_channel::<RequestResult>();
    let collect = tokio::spawn(async move {
        let mut count = 0;
        while rx.recv().await.is_some() {
            count += 1;
        }
        count
    });
    let mut pending = graphs.into_iter();
    let reason = scheduler
        .run(move || Ok(pending.next()), tx)
        .await
        .expect("run");
    assert_eq!(reason, StrategyStopReason::Completed);
    assert_eq!(collect.await.unwrap(), COUNT);
}
