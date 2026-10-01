//! Scheduler stop reasons and DAG delay / turn index.

use std::sync::Arc;

use guidellm_backend::ScriptedBackend;
use guidellm_config::{ConstraintArgs, ConstraintValue, ProfileArgs, StoppingScope};
use guidellm_scheduler::{
    ArrivalPlan, DAGExecutionState, Scheduler, StrategyConfig, StrategyStopReason,
};
use guidellm_schemas::{
    ConversationEdge, ConversationGraph, ConversationNode, GenerationRequest, HistoryContext,
    RequestSettings,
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
