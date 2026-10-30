//! Scheduler stop reasons and DAG delay / turn index.

use std::sync::Arc;

use guidellm_backend::ScriptedBackend;
use std::time::Instant;

use guidellm_config::{ConstraintArgs, ConstraintValue, ProfileArgs, ScheduleTurn, StoppingScope};
use guidellm_scheduler::{
    ArrivalPlan, DAGExecutionState, Scheduler, StrategyConfig, StrategyStopReason,
};
use guidellm_schemas::{
    ConversationEdge, ConversationGraph, ConversationNode, GenerationRequest, HistoryContext,
    RequestResult, RequestSettings,
};
use indexmap::IndexMap;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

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
                    None
                } else {
                    Some(one_node())
                }
            },
            tx,
        )
        .await;
    assert_eq!(reason, StrategyStopReason::Completed);
    let mut got = 0;
    while rx.try_recv().is_ok() {
        got += 1;
    }
    assert_eq!(got, 3);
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
        arrival: ArrivalPlan::ClosedLoop {
            permits: Some(1),
            rampup_duration: 0.0,
        },
    };
    let scheduler = Scheduler::new(backend, &constraints, &strategy, CancellationToken::new());
    let (tx, mut rx) = mpsc::unbounded_channel();
    let reason = scheduler.run(|| Some(one_node()), tx).await;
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
    let mut state = DAGExecutionState::new(chain());
    assert_eq!(state.compute_turn_index("a"), 0);
    assert_eq!(state.compute_turn_index("b"), 1);
    let (ready, _) = state.next_node_ready_at().unwrap();
    assert_eq!(ready, "a");
    state.claim_node("a").unwrap();
    state.mark_completed("a", GenerationRequest::new("a", 1, Some(1)), None);
    let (child, ready_at) = state.next_node_ready_at().unwrap();
    assert_eq!(child, "b");
    assert!(ready_at > 0.0);
    assert!(state.claim_node("b").is_err());
    state.abort();
    assert!(state.next_node_ready_at().is_none());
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
    let reason = scheduler.run(move || pending.take(), tx).await;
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
    let reason = scheduler.run(move || pending.next(), tx).await;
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
