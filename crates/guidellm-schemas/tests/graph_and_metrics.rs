//! Graph validation and metric accumulation.

use guidellm_schemas::{
    ConversationEdge, ConversationGraph, ConversationNode, ConversationParentRef,
    ConversationTurnData, GenerationRequest, GenerationResponse, GenerativeRequestStats,
    HistoryContext, MeasurementWindow, MetricsAccumulator, RequestInfo, RequestResult,
    RequestStatus, RequestTimings, UsageMetrics,
};
use indexmap::IndexMap;

fn node(id: &str) -> ConversationNode {
    ConversationNode {
        node_id: id.into(),
        agent_id: "default".into(),
        request: GenerationRequest::new(id, 1, Some(1)),
        settings: Default::default(),
    }
}

fn graph(edges: Vec<ConversationEdge>, ids: &[&str]) -> ConversationGraph {
    let mut nodes = IndexMap::new();
    for id in ids {
        nodes.insert((*id).into(), node(id));
    }
    ConversationGraph {
        graph_id: "g".into(),
        nodes,
        edges,
        request_infos: IndexMap::new(),
    }
}

/// Cycles and multiple full parents are rejected; a branch graph is valid.
///
/// ## WRITTEN BY AI ##
#[test]
fn graph_validate_cycle_and_full_parents() {
    let cycle = graph(
        vec![
            ConversationEdge {
                source_node_id: "a".into(),
                target_node_id: "b".into(),
                history_context: HistoryContext::Full,
            },
            ConversationEdge {
                source_node_id: "b".into(),
                target_node_id: "a".into(),
                history_context: HistoryContext::Full,
            },
        ],
        &["a", "b"],
    );
    assert!(cycle.validate().unwrap_err().to_string().contains("cycle"));

    let multi = graph(
        vec![
            ConversationEdge {
                source_node_id: "a".into(),
                target_node_id: "c".into(),
                history_context: HistoryContext::Full,
            },
            ConversationEdge {
                source_node_id: "b".into(),
                target_node_id: "c".into(),
                history_context: HistoryContext::Full,
            },
        ],
        &["a", "b", "c"],
    );
    assert!(multi.validate().unwrap_err().to_string().contains("full"));

    let turn = ConversationTurnData {
        node_id: "main_0".into(),
        agent_id: "default".into(),
        parents: vec![],
        columns: Default::default(),
        settings: None,
    };
    let built = ConversationGraph::from_turns(
        Some("id".into()),
        vec![(turn, GenerationRequest::new("hi", 2, Some(1)))],
    )
    .unwrap();
    assert!(built.validate().is_ok());
    let _ = ConversationParentRef {
        parent_node_id: "main_0".into(),
        history_context: HistoryContext::Last,
    };
}

fn completed(in_tokens: u64, out_tokens: u64, status: RequestStatus) -> RequestResult {
    let info = RequestInfo {
        status,
        timings: RequestTimings {
            resolve_start: Some(10.0),
            resolve_end: Some(12.0),
            request_start: Some(10.0),
            request_end: Some(12.0),
            first_token_iteration: Some(10.2),
            first_output_token_iteration: Some(10.2),
            last_token_iteration: Some(11.2),
            ..Default::default()
        },
        ..Default::default()
    };
    RequestResult {
        request: GenerationRequest::new("prompt", in_tokens, Some(out_tokens)),
        response: Some(GenerationResponse {
            text: Some("hello world".into()),
            input_metrics: UsageMetrics::from_text_tokens(in_tokens),
            output_metrics: UsageMetrics::from_text_tokens(out_tokens),
            ..Default::default()
        }),
        info,
        request_args: None,
    }
}

/// Buckets, TTFT, single-token TPOT, and sample_size are exact.
///
/// ## WRITTEN BY AI ##
#[test]
fn accumulator_buckets_and_latency() {
    let mut acc = MetricsAccumulator::new(true).with_sample_size(Some(1));
    acc.update(&completed(8, 4, RequestStatus::Completed));
    acc.update(&completed(8, 1, RequestStatus::Completed));
    let mut err = completed(3, 2, RequestStatus::Errored);
    err.response = None;
    acc.update(&err);
    let mut inc = completed(3, 9, RequestStatus::Cancelled);
    // Planned request tokens must not count; response reported none.
    inc.response.as_mut().unwrap().output_metrics = UsageMetrics::default();
    acc.update(&inc);

    let (metrics, requests) = acc.compile();
    assert_eq!(metrics.successful.request_count, 2);
    assert_eq!(metrics.errored.request_count, 1);
    assert_eq!(metrics.incomplete.request_count, 1);
    assert_eq!(requests.successful.len(), 1);
    assert_eq!(metrics.successful.input_tokens, 16);
    assert_eq!(metrics.successful.output_tokens, 5);
    let ttft = metrics.successful.time_to_first_token_ms.mean.unwrap();
    assert!((ttft - 200.0).abs() < 1e-6);
    // out_tokens == 1 does not produce a TPOT sample; the other request does.
    assert_eq!(metrics.successful.time_per_output_token_ms.count, 1);
    let tpot = metrics.successful.time_per_output_token_ms.mean.unwrap();
    // (11.2 - 10.2) / (4 - 1) seconds → 1000/3 ms
    assert!((tpot - (1000.0 / 3.0)).abs() < 1e-6);
    // Incomplete ignores planned output tokens from the request (9) when not completed.
    assert_eq!(metrics.incomplete.output_tokens, 0);
    assert!((metrics.requests_per_second - 4.0 / 2.0).abs() < 1e-6);
}

/// Response token counts win when prefer_response_metrics is set.
///
/// ## WRITTEN BY AI ##
#[test]
fn compile_stats_prefers_response_metrics() {
    let req = GenerationRequest::new("p", 10, Some(10));
    let resp = GenerationResponse {
        input_metrics: UsageMetrics::from_text_tokens(7),
        output_metrics: UsageMetrics::from_text_tokens(3),
        text: Some("ab".into()),
        ..Default::default()
    };
    let (input, output) = resp.compile_stats(&req, true, true, 0);
    assert_eq!(input.total_tokens, Some(7));
    assert_eq!(output.total_tokens, Some(3));
    let (input, output) = resp.compile_stats(&req, false, true, 0);
    assert_eq!(input.total_tokens, Some(10));
    assert_eq!(output.total_tokens, Some(10));
}

/// Predecessor delay plus scheduling delay equals dispatch delay.
///
/// ## WRITTEN BY AI ##
#[test]
fn schedule_delays_partition_dispatch() {
    let mut result = completed(4, 2, RequestStatus::Completed);
    result.info.timings.targeted_start = Some(9.0);
    result.info.timings.request_start = Some(12.0);
    result.info.timings.request_end = Some(14.0);
    result.info.timings.predecessor_completed = Some(11.0);
    let stats = GenerativeRequestStats::from_result(&result, true);
    let dispatch = stats.request_dispatch_delay.unwrap();
    let pred = stats.turn_predecessor_delay.unwrap();
    let sched = stats.turn_scheduling_delay.unwrap();
    assert!((dispatch - 3.0).abs() < 1e-9);
    assert!((pred - 2.0).abs() < 1e-9);
    assert!((pred + sched - dispatch).abs() < 1e-9);
    assert!((stats.request_scheduled_latency.unwrap() - 5.0).abs() < 1e-9);

    let mut closed = MetricsAccumulator::new(true);
    closed.update(&result);
    let (metrics, _) = closed.compile();
    assert!(metrics.request_dispatch_delay.is_none());

    let mut open = MetricsAccumulator::new(true).with_schedule(true, Some(0.95));
    open.update(&result);
    let (metrics, _) = open.compile();
    let delay = metrics.request_dispatch_delay.unwrap();
    assert!((delay.successful.unwrap().mean - 3.0).abs() < 1e-9);
    assert!(metrics.turns.is_none());
}

/// Requests that overlap the window are counted. TTFT uses the first-token
/// instant; ITL uses the span from the first token through completion.
///
/// ## WRITTEN BY AI ##
#[test]
fn warmup_window_splits_request_and_token_events() {
    let mut before_token = completed(4, 4, RequestStatus::Completed);
    before_token.info.timings.request_start = Some(10.0);
    before_token.info.timings.first_token_iteration = Some(20.0);
    before_token.info.timings.last_token_iteration = Some(50.0);
    before_token.info.timings.request_end = Some(50.0);

    let mut after_token = completed(4, 4, RequestStatus::Completed);
    after_token.info.timings.request_start = Some(10.0);
    after_token.info.timings.first_token_iteration = Some(40.0);
    after_token.info.timings.last_token_iteration = Some(50.0);
    after_token.info.timings.request_end = Some(50.0);

    let mut acc = MetricsAccumulator::new(true);
    acc.update(&before_token);
    acc.update(&after_token);
    let window = MeasurementWindow {
        request_start: 10.0,
        request_end: 50.0,
        measure_start: 30.0,
        measure_end: 80.0,
    };
    let (metrics, _) = acc.compile_window(&window, None);
    assert_eq!(metrics.request_totals.successful, 2);
    assert_eq!(metrics.successful.time_to_first_token_ms.count, 1);
    assert_eq!(metrics.successful.inter_token_latency_ms.count, 2);
    assert!((window.warmup_duration() - 20.0).abs() < 1e-9);
    assert_eq!(window.cooldown_duration(), 0.0);
}
