//! Ensure per-request JSON matches what extract_conversation.py expects.

use guidellm_schemas::{
    GenerationRequest, GenerationResponse, GenerativeRequestStats, RequestInfo, RequestResult,
    RequestStatus, RequestTimings, UsageMetrics,
};

/// Successful request samples include `request_args` with chat messages.
///
/// ## WRITTEN BY AI ##
#[test]
fn generative_request_stats_has_extractor_fields() {
    let mut info = RequestInfo::new_for_node("main_0");
    info.conversation_id = Some("graph-1".into());
    info.agent_id = Some("default".into());
    info.history_len = 2;
    info.turn_index = 1;
    info.parent_node_ids = vec!["main_0_parent".into()];
    info.status = RequestStatus::Completed;
    info.timings = RequestTimings {
        request_start: Some(100.0),
        request_end: Some(100.5),
        first_token_iteration: Some(100.1),
        first_output_token_iteration: Some(100.1),
        last_token_iteration: Some(100.4),
        token_iterations: 4,
        resolve_end: Some(100.5),
        ..Default::default()
    };

    let request_args = serde_json::json!({
        "method": null,
        "stream": true,
        "headers": null,
        "params": null,
        "body": {
            "model": "test",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hello"}]}
            ]
        },
        "files": null,
        "content": null
    });

    let result = RequestResult {
        request: GenerationRequest::new("hello", 8, Some(4)),
        response: Some(GenerationResponse {
            request_id: Some("req-1".into()),
            response_id: Some("chatcmpl-1".into()),
            text: Some("world".into()),
            input_metrics: UsageMetrics::from_text_tokens(8),
            output_metrics: UsageMetrics::from_text_tokens(4),
            ..Default::default()
        }),
        info,
        request_args: Some(request_args.to_string()),
    };

    let stats = GenerativeRequestStats::from_result(&result, true);
    let value = serde_json::to_value(&stats).unwrap();

    assert_eq!(value["type_"], "generative_request_stats");
    assert!(value.get("request_args").and_then(|v| v.as_str()).is_some());
    assert_eq!(value["output"], "world");
    assert_eq!(value["prompt_tokens"], 8);
    assert_eq!(value["output_tokens"], 4);
    assert_eq!(value["info"]["history_len"], 2);
    assert_eq!(value["info"]["turn_index"], 1);
    assert_eq!(value["info"]["node_id"], "main_0");
    assert_eq!(value["info"]["agent_id"], "default");

    let args: serde_json::Value =
        serde_json::from_str(value["request_args"].as_str().unwrap()).unwrap();
    assert!(!args["body"]["messages"].as_array().unwrap().is_empty());
}

/// Reasoning text is reported, and a reasoning-only stream has no TTFOT.
///
/// ## WRITTEN BY AI ##
#[test]
fn reasoning_output_and_ttfot_without_content() {
    let mut info = RequestInfo::new_for_node("main_0");
    info.status = RequestStatus::Completed;
    info.timings = RequestTimings {
        request_start: Some(100.0),
        request_end: Some(100.5),
        first_token_iteration: Some(100.1),
        first_output_token_iteration: None,
        last_token_iteration: Some(100.4),
        token_iterations: 2,
        ..Default::default()
    };
    let result = RequestResult {
        request: GenerationRequest::new("hello", 4, Some(2)),
        response: Some(GenerationResponse {
            request_id: Some("req-1".into()),
            reasoning_text: Some("think".into()),
            ..Default::default()
        }),
        info,
        request_args: None,
    };

    let stats = GenerativeRequestStats::from_result(&result, true);
    let value = serde_json::to_value(&stats).unwrap();

    assert_eq!(value["reasoning_output"], "think");
    assert!(value["time_to_first_token_ms"].is_number());
    assert!(value.get("time_to_first_output_token_ms").is_none());
}

/// Cache counters become a per-request hit rate, and token timings mirror the
/// Python `output_tokens_timings` / `total_tokens_timings` helpers.
///
/// ## WRITTEN BY AI ##
#[test]
fn cache_and_token_timing_helpers() {
    let mut info = RequestInfo::new_for_node("main_0");
    info.status = RequestStatus::Completed;
    info.timings = RequestTimings {
        request_start: Some(100.0),
        request_end: Some(100.5),
        first_token_iteration: Some(100.1),
        last_token_iteration: Some(100.4),
        token_iterations: 4,
        ..Default::default()
    };
    let mut input = UsageMetrics::from_text_tokens(8);
    input.cached_tokens = Some(6);
    let result = RequestResult {
        request: GenerationRequest::new("hello", 8, Some(4)),
        response: Some(GenerationResponse {
            input_metrics: input,
            output_metrics: UsageMetrics::from_text_tokens(4),
            ..Default::default()
        }),
        info,
        request_args: None,
    };

    let stats = GenerativeRequestStats::from_result(&result, true);
    assert_eq!(stats.cached_tokens, Some(6));
    assert!((stats.prefix_cache_hit_rate.unwrap() - 0.75).abs() < 1e-9);

    let output = stats.output_tokens_timings();
    assert_eq!(output.len(), 4);
    assert!((output[0].0 - 100.1).abs() < 1e-9);
    assert_eq!(output[0].1, 1.0);
    assert_eq!(output.iter().map(|(_, tokens)| tokens).sum::<f64>(), 4.0);
    assert!((output[3].0 - 100.4).abs() < 1e-9);

    let total = stats.total_tokens_timings();
    assert_eq!(total.len(), 5);
    assert_eq!(total[0].1, 8.0);

    let prompt = stats.prompt_tokens_timing().expect("prompt timing");
    assert!((prompt.0 - 100.1).abs() < 1e-9);
    assert_eq!(prompt.1, 8.0);

    let mut missing = stats;
    missing.prompt_tokens = Some(0);
    missing.cached_tokens = None;
    missing.prefix_cache_hit_rate = None;
    missing.output_tokens = None;
    missing.info.timings.token_iterations = 0;
    let fallback = missing.output_tokens_timings();
    assert_eq!(fallback.len(), 1);
    assert_eq!(fallback[0].1, 0.0);
}
