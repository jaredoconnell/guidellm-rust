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

    let compiled = acc.compile();
    // The report array is sampled, but metric compilation sees every request.
    assert_eq!(compiled.metric_requests.successful.len(), 2);
    let metrics = compiled.metrics;
    let requests = compiled.requests;
    assert_eq!(metrics.successful.request_count, 2);
    assert_eq!(metrics.errored.request_count, 1);
    assert_eq!(metrics.incomplete.request_count, 1);
    assert_eq!(requests.successful.len(), 1);
    assert_eq!(metrics.successful.input_tokens, 16);
    assert_eq!(metrics.successful.output_tokens, 5);
    let ttft = metrics.successful.time_to_first_token_ms.mean.unwrap();
    assert!((ttft - 200.0).abs() < 1e-6);
    // TPOT spans request start to the last token for every output token count,
    // including single-token responses (Python's `time_per_output_token_ms`).
    assert_eq!(metrics.successful.time_per_output_token_ms.count, 2);
    let tpot = metrics.successful.time_per_output_token_ms.mean.unwrap();
    // 4 tokens: (11.2 - 10.0) / 4 s → 300 ms; 1 token: 1200 ms; mean 750 ms.
    assert!((tpot - 750.0).abs() < 1e-6);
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
    let metrics = closed.compile().metrics;
    assert!(metrics.request_dispatch_delay.is_none());

    let mut open = MetricsAccumulator::new(true).with_schedule(true, Some(0.95));
    open.update(&result);
    let metrics = open.compile().metrics;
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
    let metrics = acc.compile_window(&window, None).metrics;
    assert_eq!(metrics.request_totals.successful, 2);
    assert_eq!(metrics.successful.time_to_first_token_ms.count, 1);
    assert_eq!(metrics.successful.inter_token_latency_ms.count, 2);
    assert!((window.warmup_duration() - 20.0).abs() < 1e-9);
    assert_eq!(window.cooldown_duration(), 0.0);
}

/// Per-request cache fields and Python-shaped distributions: missing cached
/// counts are skipped, prompt-zero hit rates are `None`, and weighted ITL
/// counts follow `output_tokens - 1`.
///
/// ## WRITTEN BY AI ##
#[test]
fn python_metrics_cache_and_weighted_itl() {
    let mut first = completed(10, 5, RequestStatus::Completed);
    if let Some(response) = &mut first.response {
        response.input_metrics.cached_tokens = Some(4);
    }
    let first_stats = GenerativeRequestStats::from_result(&first, true);
    assert_eq!(first_stats.cached_tokens, Some(4));
    assert!((first_stats.prefix_cache_hit_rate.unwrap() - 0.4).abs() < 1e-9);

    let second = completed(0, 1, RequestStatus::Completed);
    let second_stats = GenerativeRequestStats::from_result(&second, true);
    assert_eq!(second_stats.cached_tokens, None);
    assert_eq!(second_stats.prefix_cache_hit_rate, None);

    let mut errored = completed(3, 2, RequestStatus::Errored);
    errored.response = None;
    errored.info.timings.request_start = None;
    errored.info.timings.request_end = None;
    errored.info.timings.first_token_iteration = None;
    errored.info.timings.last_token_iteration = None;
    let errored_stats = GenerativeRequestStats::from_result(&errored, true);

    let metrics = guidellm_schemas::compile_python_metrics(guidellm_schemas::PythonMetricSources {
        successful: &[first_stats, second_stats],
        incomplete: &[],
        errored: std::slice::from_ref(&errored_stats),
        measure_start: 10.0,
        measure_end: 12.0,
        confidence: None,
        slo: None,
        defines_arrival_schedule: false,
        root_dispatch_delay: None,
        schedule: None,
    });

    let cached = metrics
        .cached_token_count
        .successful
        .expect("successful cache");
    assert_eq!(cached.count, 1);
    assert_eq!(cached.mean, 4.0);
    let hit_rate = metrics
        .prefix_cache_hit_rate
        .successful
        .expect("successful hit rate");
    assert_eq!(hit_rate.count, 1);
    assert!((hit_rate.mean - 0.4).abs() < 1e-9);

    let itl = metrics
        .inter_token_latency_ms
        .successful
        .expect("successful ITL");
    assert_eq!(itl.count, 4);
    assert!((itl.mean - 250.0).abs() < 1e-9);

    let latency = metrics.request_latency.errored.expect("errored latency");
    // Python records `request_latency or 0.0`, so a request without timings
    // still contributes a zero observation.
    assert_eq!(latency.count, 1);
    assert_eq!(latency.mean, 0.0);
    assert_eq!(
        metrics
            .time_per_output_token_ms
            .errored
            .expect("errored TPOT")
            .count,
        0
    );
    assert_eq!(
        metrics
            .inter_token_latency_ms
            .errored
            .expect("errored ITL")
            .count,
        0
    );

    let rps = metrics.requests_per_second.total.expect("total rps");
    // The errored request still has a resolve_end timestamp, so it counts in
    // the rate distribution.
    assert_eq!(rps.count, 3);
    assert!((rps.mean - 1.5).abs() < 1e-9);

    let otps = metrics
        .output_tokens_per_second
        .total
        .expect("total output tokens/sec");
    assert_eq!(otps.count, 6);
    assert!((otps.mean - 3.0).abs() < 1e-9);
}

/// Root dispatch delay only includes first-turn requests with a delay.
///
/// ## WRITTEN BY AI ##
#[test]
fn root_dispatch_delay_uses_preceding_nodes() {
    let mut root = completed(4, 2, RequestStatus::Completed);
    root.info.timings.targeted_start = Some(9.5);
    root.info.preceding_nodes = 0;
    let mut child = completed(4, 2, RequestStatus::Completed);
    child.info.timings.targeted_start = Some(11.0);
    child.info.preceding_nodes = 1;

    let mut acc = MetricsAccumulator::new(true).with_schedule(true, None);
    acc.update(&root);
    acc.update(&child);
    let metrics = acc
        .compile_window(
            &MeasurementWindow {
                request_start: 9.5,
                request_end: 12.0,
                measure_start: 9.5,
                measure_end: 12.0,
            },
            None,
        )
        .metrics;
    let delay = metrics.root_dispatch_delay.expect("root dispatch delay");
    assert_eq!(delay.count, 1);
    assert!((delay.mean - 0.5).abs() < 1e-9);
}

/// Per-turn metrics carry cache distributions alongside the existing fields.
///
/// ## WRITTEN BY AI ##
#[test]
fn turn_metrics_include_cache_distributions() {
    let mut first = completed(8, 2, RequestStatus::Completed);
    first.info.turn_index = 0;
    if let Some(response) = &mut first.response {
        response.input_metrics.cached_tokens = Some(4);
    }
    let mut second = completed(8, 2, RequestStatus::Completed);
    second.info.turn_index = 1;
    second.info.timings.request_start = Some(20.0);
    second.info.timings.request_end = Some(22.0);
    if let Some(response) = &mut second.response {
        response.input_metrics.cached_tokens = Some(2);
    }

    let mut acc = MetricsAccumulator::new(true);
    acc.update(&first);
    acc.update(&second);
    let metrics = acc.compile().metrics;
    let turns = metrics.turns.expect("multi-turn metrics");
    assert_eq!(turns.len(), 2);

    let turn_zero = turns[0]
        .cached_token_count
        .successful
        .as_ref()
        .expect("turn 0 cache");
    assert_eq!(turn_zero.count, 1);
    assert_eq!(turn_zero.mean, 4.0);
    let hit_zero = turns[0]
        .prefix_cache_hit_rate
        .successful
        .as_ref()
        .expect("turn 0 hit rate");
    assert!((hit_zero.mean - 0.5).abs() < 1e-9);

    let turn_one = turns[1]
        .cached_token_count
        .successful
        .as_ref()
        .expect("turn 1 cache");
    assert_eq!(turn_one.mean, 2.0);
    let hit_one = turns[1]
        .prefix_cache_hit_rate
        .successful
        .as_ref()
        .expect("turn 1 hit rate");
    assert!((hit_one.mean - 0.25).abs() < 1e-9);
}

/// Python-shaped goodput uses time-weighted rates and per-objective counts.
///
/// ## WRITTEN BY AI ##
#[test]
fn python_metrics_goodput_and_slo() {
    let successful =
        GenerativeRequestStats::from_result(&completed(8, 2, RequestStatus::Completed), true);
    let mut errored = completed(3, 0, RequestStatus::Errored);
    errored.response = None;
    let errored = GenerativeRequestStats::from_result(&errored, true);

    let slo = guidellm_schemas::GoodputSlo {
        ttft_ms: Some(300.0),
        tpot_ms: Some(2000.0),
        e2el_ms: Some(3000.0),
    };
    let metrics = guidellm_schemas::compile_python_metrics(guidellm_schemas::PythonMetricSources {
        successful: std::slice::from_ref(&successful),
        incomplete: &[],
        errored: std::slice::from_ref(&errored),
        measure_start: 10.0,
        measure_end: 12.0,
        confidence: None,
        slo: Some(&slo),
        defines_arrival_schedule: false,
        root_dispatch_delay: None,
        schedule: None,
    });

    assert!((metrics.slo_attainment.expect("attainment") - 0.5).abs() < 1e-9);
    assert_eq!(metrics.slo_determined_requests, 2);

    let request = metrics.request_goodput.expect("request goodput");
    let request_success = request.successful.expect("successful goodput");
    assert_eq!(request_success.count, 1);
    assert!((request_success.mean - 0.5).abs() < 1e-9);

    let token = metrics.output_token_goodput.expect("output token goodput");
    let token_success = token.successful.expect("successful token goodput");
    assert_eq!(token_success.count, 2);
    assert!((token_success.mean - 1.0).abs() < 1e-9);

    let by_metric = metrics
        .slo_attainment_by_metric
        .expect("per-objective attainment");
    assert_eq!(by_metric.len(), 3);
    assert_eq!(by_metric["ttft_ms"].determined_requests, 2);
    assert!((by_metric["e2el_ms"].attainment.expect("e2el") - 0.5).abs() < 1e-9);
}

/// `sample_size = 0` exports every record with payloads cleared while leaving
/// aggregate metrics and metric request sets complete.
///
/// ## WRITTEN BY AI ##
#[test]
fn zero_sample_size_exports_lightweight_records() {
    let mut acc = MetricsAccumulator::new(true).with_sample_size(Some(0));
    let mut first = completed(8, 4, RequestStatus::Completed);
    first.request_args = Some("{\"stream\": true}".into());
    acc.update(&first);
    acc.update(&completed(6, 2, RequestStatus::Completed));

    let compiled = acc.compile();
    let requests = compiled.requests;
    assert_eq!(requests.successful.len(), 2);
    for stats in &requests.successful {
        assert!(stats.request_args.is_none());
        assert!(stats.output.is_none());
        assert!(stats.reasoning_output.is_none());
        assert!(stats.tool_calls.is_none());
        assert!(stats.output_media.is_none());
        // Identifiers, timings, and usage survive.
        assert!(!stats.request_id.is_empty());
        assert_eq!(stats.request_start_time, Some(10.0));
        assert!(stats.output_tokens.is_some());
    }
    assert_eq!(compiled.metric_requests.successful.len(), 2);
    assert_eq!(compiled.metrics.successful.request_count, 2);
}

/// Positive `sample_size` reservoir-samples per status while aggregate metrics
/// still see every measurement record.
///
/// ## WRITTEN BY AI ##
#[test]
fn positive_sample_size_reservoirs_per_status() {
    let mut acc = MetricsAccumulator::new(true).with_sample_size(Some(3));
    for index in 0..12 {
        let mut result = completed(4, 2, RequestStatus::Completed);
        result.request.request_id = format!("req-{index}");
        acc.update(&result);
    }
    let mut errored = completed(4, 2, RequestStatus::Errored);
    errored.request.request_id = "err-0".into();
    acc.update(&errored);

    let compiled = acc.compile();
    assert_eq!(compiled.requests.successful.len(), 3);
    assert_eq!(compiled.requests.errored.len(), 1);
    // Every retained successful record keeps its payload.
    assert!(compiled
        .requests
        .successful
        .iter()
        .all(|stats| stats.output.as_deref() == Some("hello world")));
    // Aggregate counts are unaffected by sampling.
    assert_eq!(compiled.metrics.successful.request_count, 12);
    assert_eq!(compiled.metrics.errored.request_count, 1);
    assert_eq!(compiled.metric_requests.successful.len(), 12);
}

/// Live ITL means are weighted by token intervals, matching Python's running
/// metric weighting.
///
/// ## WRITTEN BY AI ##
#[test]
fn live_itl_is_token_weighted() {
    let mut acc = MetricsAccumulator::new(true);
    // 4 tokens → ITL 1000/3 ms weighted by 3; 2 tokens → ITL 1000 ms weighted by 1.
    acc.update(&completed(4, 4, RequestStatus::Completed));
    acc.update(&completed(4, 2, RequestStatus::Completed));
    let snap = acc.snapshot(12.0);
    let itl = snap.itl_ms.expect("live ITL");
    assert!((itl - 500.0).abs() < 1e-6, "itl={itl}");
}
