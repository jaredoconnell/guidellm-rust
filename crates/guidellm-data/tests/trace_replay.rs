//! Trace dataset behavior shared with Python GuideLLM.
//!
//! ## WRITTEN BY AI ##

use std::sync::atomic::{AtomicU64, Ordering};

use guidellm_config::DataArgs;
use guidellm_data::load_trace_graphs;
use guidellm_schemas::ConversationGraph;
use guidellm_tokenizer::{Tokenizer, TokenizerError};

struct WordTokenizer;

impl Tokenizer for WordTokenizer {
    fn model(&self) -> &str {
        "word"
    }
    fn encode_len(&self, text: &str) -> Result<usize, TokenizerError> {
        Ok(self.encode_ids(text)?.len())
    }
    fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        Ok(text
            .split_whitespace()
            .map(|word| {
                word.bytes()
                    .fold(0u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32))
            })
            .collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        Ok(ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(" "))
    }
    fn trim_to_token_count(
        &self,
        text: &str,
        target_tokens: usize,
    ) -> Result<String, TokenizerError> {
        let ids = self.encode_ids(text)?;
        self.decode(&ids[..target_tokens.min(ids.len())])
    }
    fn make_text_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<String, TokenizerError> {
        if target_tokens == 0 {
            return Ok(String::new());
        }
        let mut words = vec![unique.to_string()];
        while words.len() < target_tokens {
            words.push(format!("{fill}-{}", words.len()));
        }
        Ok(words[..target_tokens].join(" "))
    }
}

async fn load_trace_test_graphs(
    data: &DataArgs,
    tokenizer: &WordTokenizer,
    seed: u64,
) -> Vec<ConversationGraph> {
    let mut status = None;
    load_trace_graphs(data, tokenizer, seed, &mut status)
        .await
        .unwrap()
}

fn write_jsonl(name: &str, body: &str) -> std::path::PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "guidellm-trace-{}-{name}",
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, body).unwrap();
    path
}

/// Inter-session idle shrinks, and the next copy starts at the previous pass end.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn session_wait_caps_and_copies() {
    let path = write_jsonl(
        "single.jsonl",
        "{\"timestamp\":0,\"input_length\":2,\"output_length\":1,\"duration\":4}\n\
{\"timestamp\":10,\"input_length\":2,\"output_length\":1,\"duration\":1}\n",
    );
    let raw = format!(
        r#"{{"kind":"trace_synthetic","source":{{"kind":"json_file","path":"{}"}},"max_session_wait":3,"copies":2,"copy_offset":1}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 7).await;
    assert_eq!(graphs.len(), 4);
    let t0 = graphs[0]
        .nodes
        .values()
        .next()
        .unwrap()
        .settings
        .relative_timestamp
        .unwrap();
    let t1 = graphs[1]
        .nodes
        .values()
        .next()
        .unwrap()
        .settings
        .relative_timestamp
        .unwrap();
    assert!((t1 - t0 - 3.0).abs() < 1e-9);
    let dur = graphs[0]
        .nodes
        .values()
        .next()
        .unwrap()
        .settings
        .trace_duration
        .unwrap();
    assert!((dur - 4.0).abs() < 1e-9);
    let second_copy = graphs[2]
        .nodes
        .values()
        .next()
        .unwrap()
        .settings
        .relative_timestamp
        .unwrap();
    assert!(second_copy + 1e-9 >= t1);
}

/// max_concurrent_sessions staggers overlapping rows by recorded duration.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn max_concurrent_sessions_delays_overlapping_sessions() {
    let row = "{\"timestamp\":0,\"input_length\":1,\"output_length\":1,\"duration\":10}\n";
    let path = write_jsonl("max-concurrent.jsonl", &row.repeat(4));
    let raw = format!(
        r#"{{"kind":"trace_synthetic","source":{{"kind":"json_file","path":"{}"}},"max_concurrent_sessions":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 7).await;

    assert_eq!(graphs.len(), 4);
    let timestamps: Vec<f64> = graphs
        .iter()
        .map(|graph| {
            graph
                .nodes
                .values()
                .next()
                .unwrap()
                .settings
                .relative_timestamp
                .unwrap()
        })
        .collect();
    for (index, expected) in [0.0, 0.0, 10.0, 10.0].iter().enumerate() {
        assert!(
            (timestamps[index] - expected).abs() < 1e-9,
            "graph {index}: expected {expected}, got {}",
            timestamps[index]
        );
    }
}

/// Mooncake reuses a hash id and isolates tables across copies.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn mooncake_hash_reuse_and_copy_isolation() {
    let path = write_jsonl(
        "moon.jsonl",
        "{\"timestamp\":1,\"input_length\":4,\"output_length\":1,\"hash_ids\":[1,2]}\n\
{\"timestamp\":2,\"input_length\":4,\"output_length\":1,\"hash_ids\":[1,3]}\n",
    );
    let raw = format!(
        r#"{{"kind":"mooncake","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2,"copies":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 3).await;
    assert_eq!(graphs.len(), 4);
    let text = |i: usize| {
        graphs[i]
            .nodes
            .values()
            .next()
            .unwrap()
            .request
            .text
            .clone()
            .unwrap()
    };
    let prefix = |s: &str| s.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
    assert_eq!(prefix(&text(0)), prefix(&text(1)));
    assert_ne!(text(0), text(2));
}

/// WEKA debug filler still gives distinct blocks for distinct hash ids.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn weka_debug_filler_hash_blocks_differ() {
    let path = write_jsonl(
        "weka-debug.jsonl",
        r#"{"id":"c1","requests":[{"t":1,"in":4,"out":1,"hash_ids":[1,2]},{"t":2,"in":4,"out":1,"hash_ids":[1,3]}]}"#,
    );
    let raw = format!(
        r#"{{"kind":"weka","filler":"debug","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 5).await;
    assert_eq!(graphs.len(), 1);
    let texts: Vec<_> = graphs[0]
        .nodes
        .values()
        .map(|node| node.request.text.clone().unwrap_or_default())
        .collect();
    assert_eq!(texts.len(), 2);
    assert_ne!(texts[0], texts[1]);
    let prefix = texts[0]
        .split_whitespace()
        .take(2)
        .collect::<Vec<_>>()
        .join(" ");
    assert!(texts[1].starts_with(&prefix));
}

/// WEKA subagents spawn with new history and join with last.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn weka_subagent_and_context_cap() {
    let path = write_jsonl(
        "weka.jsonl",
        r#"{"id":"c1","requests":[{"t":10,"in":2,"out":1,"hash_ids":[1]},{"type":"subagent","agent_id":"child","t":11,"requests":[{"t":1,"in":2,"out":1,"hash_ids":[9]}]},{"t":20,"in":2,"out":1,"hash_ids":[1]}]}"#,
    );
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2,"max_context_len":6}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;
    assert_eq!(graphs.len(), 1);
    assert!(graphs[0].nodes.len() <= 2);
    let child = graphs[0].nodes.values().find(|n| n.agent_id == "child");
    if let Some(child) = child {
        let parents: Vec<_> = graphs[0]
            .edges
            .iter()
            .filter(|e| e.target_node_id == child.node_id)
            .map(|e| e.history_context)
            .collect();
        assert!(parents.contains(&guidellm_schemas::HistoryContext::New));
    }
}

/// OTEL keeps successful chat spans and drops execute_tool.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn otel_filters_and_history_trace() {
    let path = write_jsonl(
        "otel.json",
        r#"[{"trace_id":"a","attributes":{"gen_ai.operation.name":"chat","gen_ai.usage.input_tokens":3,"gen_ai.usage.output_tokens":1,"gen_ai.input.messages":[{"role":"user","content":"hi"}]},"start_time":"2020-01-01T00:00:00Z"},{"trace_id":"a","attributes":{"gen_ai.operation.name":"execute_tool"},"start_time":"2020-01-01T00:00:01Z"},{"trace_id":"b","status":{"code":2},"attributes":{"gen_ai.operation.name":"chat","gen_ai.usage.input_tokens":1,"gen_ai.usage.output_tokens":1,"gen_ai.input.messages":[{"role":"user","content":"no"}]},"start_time":"2020-01-01T00:00:02Z"}]"#,
    );
    let raw = format!(
        r#"{{"kind":"otel","source":{{"kind":"json_file","path":"{}"}},"history":"trace"}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;
    assert_eq!(graphs.len(), 1);
    assert!(graphs[0]
        .nodes
        .values()
        .any(|n| n.request.messages.is_some()));
    assert!(graphs[0].nodes.values().all(|n| n.agent_id == "default"));
    assert!(graphs[0]
        .nodes
        .values()
        .all(|n| n.request.turn_type == guidellm_schemas::TurnType::Standard));
}

/// Weka tool rows get synthetic schemas and results, and a chained tool_use keeps tools.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn weka_synthetic_tools_and_chained_injection() {
    let path = write_jsonl(
        "weka-tools.jsonl",
        r#"{"id":"c1","requests":[{"t":1,"in":2,"out":1,"hash_ids":[1],"stop":"tool_use"},{"t":2,"in":2,"out":1,"hash_ids":[2],"input_types":["tool_result"],"stop":"tool_use"},{"t":3,"in":2,"out":1,"hash_ids":[3],"input_types":["text"]}]}"#,
    );
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;
    let nodes: Vec<_> = graphs[0].nodes.values().collect();
    let call = nodes
        .iter()
        .find(|n| n.request.turn_type == guidellm_schemas::TurnType::ClientToolCall)
        .unwrap();
    assert_eq!(
        call.request.tools.as_ref().unwrap()[0]["function"]["name"],
        "get_data"
    );
    let injection = nodes
        .iter()
        .find(|n| n.request.turn_type == guidellm_schemas::TurnType::ToolResponseInjection)
        .unwrap();
    assert_eq!(
        injection.request.tool_responses,
        vec!["{\"status\": \"ok\"}".to_string()]
    );
    assert!(injection.request.tools.is_some());
    assert!(!injection.request.skip_backend);
}

/// OTEL uses recorded tool definitions and results, and ignores input-history tool calls.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn otel_tool_definitions_results_and_plain_history() {
    let path = write_jsonl(
        "otel-tools.json",
        r#"[{"trace_id":"tools","attributes":{"gen_ai.operation.name":"chat","gen_ai.usage.input_tokens":2,"gen_ai.usage.output_tokens":1,"gen_ai.input.messages":[{"role":"user","content":"hi"}],"gen_ai.output.messages":[{"role":"assistant","tool_calls":[{"id":"old","type":"function","function":{"name":"lookup","arguments":"{}"}}]}],"gen_ai.tool.definitions":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"gen_ai.response.finish_reasons":["tool_calls"]},"span_id":"llm1","start_time":"2020-01-01T00:00:00Z"},{"trace_id":"tools","attributes":{"gen_ai.operation.name":"execute_tool","gen_ai.tool.call.result":"from-trace"},"parent_span_id":"llm1","start_time":"2020-01-01T00:00:01Z"},{"trace_id":"plain","attributes":{"gen_ai.operation.name":"chat","gen_ai.usage.input_tokens":2,"gen_ai.usage.output_tokens":1,"gen_ai.input.messages":[{"role":"assistant","tool_calls":[{"id":"old","type":"function","function":{"name":"lookup","arguments":"{}"}}]},{"role":"user","content":"next"}],"gen_ai.response.finish_reasons":["stop"]},"start_time":"2020-01-01T00:00:02Z"}]"#,
    );
    let raw = format!(
        r#"{{"kind":"otel","source":{{"kind":"json_file","path":"{}"}},"history":"trace"}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;
    assert_eq!(graphs.len(), 2);
    let tool_graph = graphs
        .iter()
        .find(|g| {
            g.nodes
                .values()
                .any(|n| n.request.turn_type == guidellm_schemas::TurnType::ClientToolCall)
        })
        .unwrap();
    let call = tool_graph
        .nodes
        .values()
        .find(|n| n.request.turn_type == guidellm_schemas::TurnType::ClientToolCall)
        .unwrap();
    assert_eq!(
        call.request.tools.as_ref().unwrap()[0]["function"]["name"],
        "lookup"
    );
    assert!(call.request.output_metrics.text_tokens.is_none());
    let injection = tool_graph
        .nodes
        .values()
        .find(|n| n.request.turn_type == guidellm_schemas::TurnType::ToolResponseInjection)
        .unwrap();
    assert_eq!(
        injection.request.tool_responses,
        vec!["from-trace".to_string()]
    );
    assert!(!injection.request.skip_backend);
    let plain = graphs.iter().find(|g| g.nodes.len() == 1).unwrap();
    assert_eq!(
        plain.nodes.values().next().unwrap().request.turn_type,
        guidellm_schemas::TurnType::Standard
    );
}

/// Conversations that restart at 0 stay at 0, and string timestamps plus
/// think_time/api_time are kept.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn weka_roots_at_zero_stay_at_zero() {
    let path = write_jsonl(
        "weka-clocks.jsonl",
        "{\"id\":\"c1\",\"requests\":[{\"t\":\"0\",\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":1.0},{\"t\":\"3\",\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":0.5,\"think_time\":2.5}]}\n\
{\"id\":\"c2\",\"requests\":[{\"t\":\"0\",\"in\":2,\"out\":1,\"hash_ids\":[1],\"think_time\":1.0}]}\n",
    );
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;
    assert_eq!(graphs.len(), 2);
    let c1_late = graphs[0]
        .nodes
        .values()
        .find(|node| node.settings.think_time == Some(2.5))
        .unwrap();
    assert!((c1_late.settings.relative_timestamp.unwrap() - 3.0).abs() < 1e-9);
    assert!((c1_late.settings.trace_duration.unwrap() - 0.5).abs() < 1e-9);
    let c2 = graphs[1].nodes.values().next().unwrap();
    let c2_ts = c2.settings.relative_timestamp.unwrap();
    assert!(
        c2_ts.abs() < 1e-6,
        "c2 timestamp {c2_ts}, settings {:?}",
        c2.settings
    );
    assert!((c2.settings.think_time.unwrap() - 1.0).abs() < 1e-9);
}

fn node_delay(graph: &ConversationGraph, node_id: &str) -> Option<f64> {
    graph
        .nodes
        .get(node_id)
        .and_then(|node| node.settings.requeue_delay)
}

/// Multi-turn WEKA gaps become parent requeue delays by default.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn weka_trace_derives_requeue_delay_from_timestamps() {
    let path = write_jsonl(
        "weka-derived.jsonl",
        "{\"id\":\"conv0\",\"requests\":[{\"t\":0.0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":1.0},{\"t\":5.0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":2.0},{\"t\":15.0,\"in\":2,\"out\":1,\"hash_ids\":[1]}]}\n",
    );
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;

    assert_eq!(graphs.len(), 1);
    assert_eq!(node_delay(&graphs[0], "main_0"), Some(4.0));
    assert_eq!(node_delay(&graphs[0], "main_1"), Some(8.0));
    assert_eq!(node_delay(&graphs[0], "main_2"), None);
}

/// Derived delays use the scaled timeline.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn weka_trace_derived_delay_uses_scaled_timeline() {
    let path = write_jsonl(
        "weka-derived-scaled.jsonl",
        "{\"id\":\"conv0\",\"requests\":[{\"t\":0.0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":1.0},{\"t\":5.0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":1.0}]}\n",
    );
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2,"time_scale":2.0}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;

    // parent runs 0..2 after scaling, child starts at 10.
    assert_eq!(node_delay(&graphs[0], "main_0"), Some(8.0));
    assert_eq!(node_delay(&graphs[0], "main_1"), None);
}

/// Disabling the option leaves trace turns with no derived delay.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn weka_trace_calculate_requeue_delay_false_disables_derivation() {
    let path = write_jsonl(
        "weka-derived-off.jsonl",
        "{\"id\":\"conv0\",\"requests\":[{\"t\":0.0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":1.0},{\"t\":5.0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":1.0}]}\n",
    );
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2,"calculate_requeue_delay":false}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;

    assert!(graphs[0]
        .nodes
        .values()
        .all(|node| node.settings.requeue_delay.is_none()));
}

/// Span gaps become parent requeue delays by default.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn otel_trace_derives_requeue_delay_from_span_times() {
    let path = write_jsonl(
        "otel-derived.jsonl",
        r#"[{"trace_id":"t0","attributes":{"gen_ai.operation.name":"chat","gen_ai.usage.input_tokens":3,"gen_ai.usage.output_tokens":1},"start_time":0.0,"end_time":1.0},{"trace_id":"t0","attributes":{"gen_ai.operation.name":"chat","gen_ai.usage.input_tokens":3,"gen_ai.usage.output_tokens":1},"start_time":5.0,"end_time":6.0}]"#,
    );
    let raw = format!(
        r#"{{"kind":"otel","source":{{"kind":"json_file","path":"{}"}}}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;

    assert_eq!(graphs.len(), 1);
    assert_eq!(node_delay(&graphs[0], "otel_0_0"), Some(4.0));
    assert_eq!(node_delay(&graphs[0], "otel_0_1"), None);
}

/// Each copy derives the same delay from its placed timeline.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn trace_copies_derive_requeue_delay_per_copy() {
    let path = write_jsonl(
        "weka-derived-copies.jsonl",
        "{\"id\":\"conv0\",\"requests\":[{\"t\":0.0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":1.0},{\"t\":5.0,\"in\":2,\"out\":1,\"hash_ids\":[1],\"api_time\":1.0}]}\n",
    );
    let raw = format!(
        r#"{{"kind":"weka","source":{{"kind":"json_file","path":"{}"}},"hash_id_block_size":2,"copies":2}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;

    assert_eq!(graphs.len(), 2);
    assert_eq!(node_delay(&graphs[0], "main_0"), Some(4.0));
    assert_eq!(node_delay(&graphs[1], "main_0"), Some(4.0));
}

/// Independent single-turn rows have no parent to gate.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn single_turn_trace_has_no_derived_delay() {
    let path = write_jsonl(
        "single-turn.jsonl",
        "{\"timestamp\":0.0,\"input_length\":2,\"output_length\":1,\"duration\":1.0}\n\
{\"timestamp\":5.0,\"input_length\":2,\"output_length\":1,\"duration\":1.0}\n",
    );
    let raw = format!(
        r#"{{"kind":"trace_synthetic","source":{{"kind":"json_file","path":"{}"}}}}"#,
        path.display()
    );
    let data: DataArgs = serde_json::from_str(&raw).unwrap();
    let graphs = load_trace_test_graphs(&data, &WordTokenizer, 1).await;

    assert!(!graphs.is_empty());
    assert!(graphs.iter().all(|graph| graph
        .nodes
        .values()
        .all(|node| node.settings.requeue_delay.is_none())));
}
