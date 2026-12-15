//! `/v1/responses` body, JSON decode, and SSE events.

use guidellm_config::OpenaiHttpBackendArgs;
use guidellm_schemas::{
    GenerationRequest, ToolCall, ToolCallFunction, TurnType, DEFAULT_SYNTHETIC_TOOL_RESPONSE,
};
use serde_json::{json, Map, Value};

use crate::openai::{apply_extras_body, effective_stream};
use crate::HistoryMessage;

use super::{Decoded, SseStep, ToolArguments, ToolStart, UsageStyle};

const FUNCTION_DETAIL_KEYS: &[&str] = &["name", "description", "parameters", "strict"];

/// Build a `/v1/responses` request body. History is either replayed inline
/// as `input` items, or (when `server_history` is set) referenced via
/// `previous_response_id`, letting the server retain context instead.
pub(crate) fn build_responses_body(
    args: &OpenaiHttpBackendArgs,
    request: &GenerationRequest,
    history: &[HistoryMessage],
) -> Value {
    let mut body = Map::new();
    if !args.model.is_empty() {
        body.insert("model".into(), json!(args.model));
    }
    if effective_stream(args) {
        // Responses usage arrives on `response.completed`, not via stream_options.
        body.insert("stream".into(), json!(true));
    }
    let chained = request.tools.is_some() && request.turn_type == TurnType::ToolResponseInjection;
    let constrain = request.turn_type == TurnType::ClientToolCall || chained;
    if !constrain {
        if let Some(max) = request.output_metrics.text_tokens.or(args.max_tokens) {
            body.insert("max_output_tokens".into(), json!(max));
            body.insert("stop".into(), Value::Null);
            body.insert("ignore_eos".into(), json!(true));
        }
    }
    // Extras merge after model/stream/limits but before the generated input.
    apply_extras_body(&mut body, args.extras.as_ref());
    if constrain {
        for key in [
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "stop",
            "ignore_eos",
        ] {
            body.remove(key);
        }
    }
    if let Some(prefix) = &request.prefix {
        if !prefix.is_empty() {
            body.insert("instructions".into(), json!(prefix));
        }
    }

    let use_server_history = args.server_history && !history.is_empty();
    let mut input = Vec::new();
    if !use_server_history {
        for message in history {
            push_history_item(&mut input, message);
        }
    }
    if request.turn_type == TurnType::ToolResponseInjection && !use_server_history {
        input.extend(function_call_outputs(pending_tool_calls(history), request));
    } else if request.turn_type != TurnType::ToolResponseInjection {
        if let Some(text) = &request.text {
            let mut part = json!({"type": "input_text", "text": text});
            if let Some(extras) = args
                .extras
                .as_ref()
                .and_then(|extras| extras.content.as_ref())
            {
                if let Some(object) = part.as_object_mut() {
                    for (key, value) in extras {
                        object.insert(key.clone(), value.clone());
                    }
                }
            }
            input.push(json!({
                "role": "user",
                "content": [part],
            }));
        }
    }
    if use_server_history {
        if let Some(id) = history
            .iter()
            .rev()
            .find_map(|message| message.response_id.as_deref())
        {
            body.insert("previous_response_id".into(), json!(id));
        }
        if request.turn_type == TurnType::ToolResponseInjection {
            let outputs = function_call_outputs(pending_tool_calls(history), request);
            input.splice(0..0, outputs);
        }
    }
    body.insert("input".into(), Value::Array(input));
    apply_response_tools(&mut body, request);
    Value::Object(body)
}

/// Convert one replayed `HistoryMessage` into a Responses `input` item
/// (`function_call_output` for tool results, `function_call` per tool call
/// on an assistant turn, or a plain role/content item otherwise).
fn push_history_item(items: &mut Vec<Value>, message: &HistoryMessage) {
    if message.role == "tool" {
        items.push(json!({
            "type": "function_call_output",
            "call_id": message.tool_call_id.as_deref().unwrap_or(""),
            "output": message.content,
        }));
        return;
    }
    if message.role == "assistant" {
        if let Some(calls) = &message.tool_calls {
            // Injection turns can return follow-up tool calls, so replay any
            // assistant text/reasoning before the paired function_call items.
            if message.turn_type == TurnType::ToolResponseInjection && !message.content.is_empty() {
                items.push(json!({"role": "assistant", "content": message.content}));
            }
            for call in calls {
                items.push(tool_call_item(call));
            }
            return;
        }
        items.push(json!({"role": "assistant", "content": message.content}));
        return;
    }
    items.push(json!({
        "role": "user",
        "content": [{"type": "input_text", "text": message.content}],
    }));
}

/// Render one tool call as a Responses `function_call` input item.
fn tool_call_item(call: &ToolCall) -> Value {
    json!({
        "type": "function_call",
        "call_id": call.id,
        "name": call.function.name,
        "arguments": call.function.arguments,
    })
}

/// Live tool-call ids from the most recent assistant turn in `history`.
fn pending_tool_calls(history: &[HistoryMessage]) -> Vec<ToolCall> {
    history
        .iter()
        .rev()
        .find(|message| message.role == "assistant")
        .and_then(|message| message.tool_calls.clone())
        .unwrap_or_default()
}

/// Build `function_call_output` items pairing each pending `calls` entry
/// with a dataset-provided tool response (or a default placeholder).
fn function_call_outputs(calls: Vec<ToolCall>, request: &GenerationRequest) -> Vec<Value> {
    calls
        .into_iter()
        .enumerate()
        .map(|(index, call)| {
            let output = request
                .tool_responses
                .get(index)
                .cloned()
                .unwrap_or_else(|| DEFAULT_SYNTHETIC_TOOL_RESPONSE.to_string());
            json!({
                "type": "function_call_output",
                "call_id": call.id,
                "output": output,
            })
        })
        .collect()
}

/// Set flattened `tools`/`tool_choice` on a Responses body for client-side
/// tool turns (server-side tools are configured on the server, not here).
fn apply_response_tools(body: &mut Map<String, Value>, request: &GenerationRequest) {
    let Some(tools) = &request.tools else {
        return;
    };
    if request.turn_type == TurnType::ServerToolCall {
        return;
    }
    let flattened: Vec<Value> = tools.iter().map(flatten_tool).collect();
    body.insert("tools".into(), Value::Array(flattened));
    let requests_tools = request.turn_type == TurnType::ClientToolCall
        || request.turn_type == TurnType::ToolResponseInjection;
    let choice = if requests_tools {
        request.tool_choice.as_deref().unwrap_or("required")
    } else {
        "none"
    };
    body.insert("tool_choice".into(), json!(choice));
}

/// Chat tool defs nest fields under `function`. Responses expects them at the top level.
fn flatten_tool(tool: &Value) -> Value {
    let Some(function) = tool.get("function") else {
        return tool.clone();
    };
    if tool.get("name").is_some() {
        return tool.clone();
    }
    let mut converted = Map::new();
    converted.insert(
        "type".into(),
        tool.get("type")
            .cloned()
            .unwrap_or_else(|| json!("function")),
    );
    for key in FUNCTION_DETAIL_KEYS {
        if let Some(value) = function.get(*key) {
            converted.insert((*key).to_string(), value.clone());
        }
    }
    Value::Object(converted)
}

/// Decode a non-streamed `/v1/responses` JSON response: concatenates all
/// `output_text` parts across `message` items and collects `function_call` items.
pub(crate) fn decode(data: &Value) -> Decoded {
    let mut texts = String::new();
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut summary_parts: Vec<String> = Vec::new();
    let mut calls = Vec::new();
    let mut saw_message = false;
    if let Some(output) = data.get("output").and_then(Value::as_array) {
        for item in output {
            if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                for content in item
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if content.get("type").and_then(Value::as_str) == Some("reasoning_text") {
                        if let Some(text) = content
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|text| !text.is_empty())
                        {
                            reasoning_parts.push(text.to_string());
                        }
                    }
                }
                for summary in item
                    .get("summary")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if let Some(text) = summary
                        .get("text")
                        .and_then(Value::as_str)
                        .filter(|text| !text.is_empty())
                    {
                        summary_parts.push(text.to_string());
                    }
                }
            }
            match item.get("type").and_then(Value::as_str) {
                Some("message") => {
                    saw_message = true;
                    if let Some(parts) = item.get("content").and_then(Value::as_array) {
                        for part in parts {
                            if part.get("type").and_then(Value::as_str) == Some("output_text") {
                                if let Some(text) = part.get("text").and_then(Value::as_str) {
                                    texts.push_str(text);
                                }
                            }
                        }
                    }
                }
                Some("function_call") => calls.push(ToolCall {
                    id: item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    type_: "function".into(),
                    function: ToolCallFunction {
                        name: item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        arguments: item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    },
                }),
                _ => {}
            }
        }
    }
    let tool_calls = if calls.is_empty() { None } else { Some(calls) };
    let text = if saw_message {
        Some(texts)
    } else if tool_calls.is_none() {
        Some(String::new())
    } else {
        None
    };
    // Prefer full reasoning content; use summaries only when there is none,
    // so a response carrying both is never counted twice.
    let reasoning = if !reasoning_parts.is_empty() {
        Some(reasoning_parts.concat())
    } else if !summary_parts.is_empty() {
        Some(summary_parts.concat())
    } else {
        None
    };
    Decoded {
        text,
        reasoning,
        tool_calls,
        response_id: data.get("id").and_then(Value::as_str).map(str::to_string),
        usage: data.get("usage").filter(|v| !v.is_null()).cloned(),
        response_metrics: data.get("metrics").filter(|v| !v.is_null()).cloned(),
        usage_style: UsageStyle::Responses,
        audio_events: Vec::new(),
    }
}

/// Parse one Responses SSE line. `event:` lines are ignored; the type is on the JSON.
pub(crate) fn sse_line(line: &str) -> Option<SseStep> {
    let line = line.trim();
    if line.is_empty() || !line.starts_with("data:") {
        return None;
    }
    let data = line.trim_start_matches("data:").trim();
    if data == "[DONE]" {
        return Some(SseStep {
            done: true,
            text_delta: None,
            reasoning_delta: None,
            tool_start: None,
            tool_arguments: None,
            usage: None,
            response_id: None,
            error: None,
        });
    }
    let Ok(chunk) = serde_json::from_str::<Value>(data) else {
        // A `data:` line that is not JSON is a protocol violation, not an
        // ignorable event; surface it so the request cannot silently succeed.
        return Some(SseStep {
            done: true,
            error: Some("malformed JSON in Responses SSE data".into()),
            text_delta: None,
            reasoning_delta: None,
            tool_start: None,
            tool_arguments: None,
            usage: None,
            response_id: None,
        });
    };
    let event_type = chunk.get("type").and_then(Value::as_str).unwrap_or("");
    if matches!(
        event_type,
        "response.reasoning_text.delta" | "response.reasoning_summary_text.delta"
    ) {
        let delta = chunk.get("delta").and_then(Value::as_str).unwrap_or("");
        if delta.is_empty() {
            return None;
        }
        return Some(SseStep {
            done: false,
            text_delta: None,
            reasoning_delta: Some(delta.to_string()),
            tool_start: None,
            tool_arguments: None,
            usage: None,
            response_id: None,
            error: None,
        });
    }
    if event_type == "response.output_text.delta" {
        let delta = chunk.get("delta").and_then(Value::as_str).unwrap_or("");
        if delta.is_empty() {
            return None;
        }
        return Some(SseStep {
            done: false,
            text_delta: Some(delta.to_string()),
            reasoning_delta: None,
            tool_start: None,
            tool_arguments: None,
            usage: None,
            response_id: None,
            error: None,
        });
    }
    if event_type == "response.output_item.added"
        && chunk.pointer("/item/type").and_then(Value::as_str) == Some("function_call")
    {
        let item = &chunk["item"];
        return Some(SseStep {
            done: false,
            text_delta: None,
            reasoning_delta: None,
            tool_start: Some(ToolStart {
                index: chunk
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
                id: item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                name: item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                arguments: item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            }),
            tool_arguments: None,
            usage: None,
            response_id: None,
            error: None,
        });
    }
    if event_type == "response.function_call_arguments.delta"
        || event_type == "response.function_call_arguments.done"
    {
        // `.done` replaces accumulated fragments only when the event carries an
        // `arguments` key; an absent key preserves what the deltas built.
        let (replace, text) = if event_type.ends_with(".done") {
            match chunk.get("arguments") {
                Some(value) => (true, value.as_str().unwrap_or("").to_string()),
                None => (false, String::new()),
            }
        } else {
            (
                false,
                chunk
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            )
        };
        return Some(SseStep {
            done: false,
            text_delta: None,
            reasoning_delta: None,
            tool_start: None,
            tool_arguments: Some(ToolArguments {
                index: chunk
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
                replace,
                text,
            }),
            usage: None,
            response_id: None,
            error: None,
        });
    }
    if matches!(
        event_type,
        "response.completed" | "response.failed" | "response.incomplete"
    ) {
        let resp = chunk.get("response").cloned().unwrap_or(Value::Null);
        let error = match event_type {
            "response.failed" => Some(
                resp.pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("response failed")
                    .to_string(),
            ),
            "response.incomplete" => Some(
                resp.pointer("/incomplete_details/reason")
                    .and_then(Value::as_str)
                    .map(|reason| format!("response incomplete: {reason}"))
                    .unwrap_or_else(|| "response incomplete".to_string()),
            ),
            _ => None,
        };
        return Some(SseStep {
            done: true,
            error,
            text_delta: None,
            reasoning_delta: None,
            tool_start: None,
            tool_arguments: None,
            usage: resp.get("usage").filter(|v| !v.is_null()).cloned(),
            response_id: resp.get("id").and_then(Value::as_str).map(str::to_string),
        });
    }
    if let Some(id) = chunk.pointer("/response/id").and_then(Value::as_str) {
        return Some(SseStep {
            done: false,
            error: None,
            text_delta: None,
            reasoning_delta: None,
            tool_start: None,
            tool_arguments: None,
            usage: None,
            response_id: Some(id.to_string()),
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Responses uses `input`, `instructions`, and `max_output_tokens` without stream_options.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn responses_body_shape() {
        let args = OpenaiHttpBackendArgs {
            model: "m".into(),
            stream: true,
            ..Default::default()
        };
        let mut request = GenerationRequest::new("next", 3, Some(5));
        request.prefix = Some("be brief".into());
        let history = [HistoryMessage {
            role: "user".into(),
            content: "prev".into(),
            ..Default::default()
        }];
        let body = build_responses_body(&args, &request, &history);
        assert_eq!(body["stream"], true);
        assert!(body.get("stream_options").is_none());
        assert_eq!(body["max_output_tokens"], 5);
        assert_eq!(body["instructions"], "be brief");
        assert_eq!(body["input"][0]["content"][0]["type"], "input_text");
        assert_eq!(body["input"][0]["content"][0]["text"], "prev");
        assert_eq!(body["input"][1]["content"][0]["text"], "next");
    }

    /// Server history sends the previous response id and skips replayed turns.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn server_history_uses_previous_response_id() {
        let args = OpenaiHttpBackendArgs {
            model: "m".into(),
            stream: false,
            server_history: true,
            ..Default::default()
        };
        let request = GenerationRequest::new("next", 1, Some(2));
        let history = [HistoryMessage {
            role: "assistant".into(),
            content: "old".into(),
            response_id: Some("resp_1".into()),
            ..Default::default()
        }];
        let body = build_responses_body(&args, &request, &history);
        assert_eq!(body["previous_response_id"], "resp_1");
        assert_eq!(body["input"].as_array().unwrap().len(), 1);
        assert_eq!(body["input"][0]["content"][0]["text"], "next");
    }

    fn weather_call(id: &str, city: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            type_: "function".into(),
            function: ToolCallFunction {
                name: "get_weather".into(),
                arguments: format!(r#"{{"city": "{city}"}}"#),
            },
        }
    }

    /// A multi-step injection turn replays assistant text/reasoning before its
    /// follow-up function_call items, keeping the next output paired by call_id.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn injection_history_replays_text_and_follow_up_tool_calls() {
        let reasoning = guidellm_config::MultiturnReasoning::Bool(true)
            .wrap(Some("Need London too."))
            .unwrap();
        let cases = [
            (String::new(), None),
            (
                "Checking London.".to_string(),
                Some("Checking London.".to_string()),
            ),
            (
                format!("{reasoning}Checking London."),
                Some(format!("{reasoning}Checking London.")),
            ),
            (reasoning.clone(), Some(reasoning)),
        ];

        for (index, (content, expected_content)) in cases.into_iter().enumerate() {
            let args = OpenaiHttpBackendArgs {
                model: "m".into(),
                stream: false,
                ..Default::default()
            };
            let mut request = GenerationRequest::new("", 0, None);
            request.turn_type = TurnType::ToolResponseInjection;
            request.text = None;
            request.tool_responses = vec!["sunny, 70F".into()];

            let history = [
                HistoryMessage {
                    role: "user".into(),
                    content: "Weather in Paris and London?".into(),
                    ..Default::default()
                },
                HistoryMessage {
                    role: "assistant".into(),
                    tool_calls: Some(vec![weather_call("call_1", "Paris")]),
                    turn_type: TurnType::ClientToolCall,
                    ..Default::default()
                },
                HistoryMessage {
                    role: "tool".into(),
                    content: "rainy, 57F".into(),
                    tool_call_id: Some("call_1".into()),
                    ..Default::default()
                },
                HistoryMessage {
                    role: "assistant".into(),
                    content,
                    tool_calls: Some(vec![weather_call("call_2", "London")]),
                    turn_type: TurnType::ToolResponseInjection,
                    ..Default::default()
                },
            ];

            let body = build_responses_body(&args, &request, &history);
            let mut expected = vec![
                json!({
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": r#"{"city": "Paris"}"#,
                }),
                json!({
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "rainy, 57F",
                }),
            ];
            if let Some(content) = expected_content {
                expected.push(json!({"role": "assistant", "content": content}));
            }
            expected.extend([
                json!({
                    "type": "function_call",
                    "call_id": "call_2",
                    "name": "get_weather",
                    "arguments": r#"{"city": "London"}"#,
                }),
                json!({
                    "type": "function_call_output",
                    "call_id": "call_2",
                    "output": "sunny, 70F",
                }),
            ]);

            let input = body["input"].as_array().unwrap();
            assert_eq!(&input[1..], expected.as_slice(), "case {index}");
        }
    }

    /// Chat-shaped tool definitions are flattened, and usage uses input/output token names.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn tools_flatten_and_usage_decodes() {
        let args = OpenaiHttpBackendArgs {
            model: "m".into(),
            stream: false,
            ..Default::default()
        };
        let mut request = GenerationRequest::new("ask", 1, Some(4));
        request.turn_type = TurnType::ClientToolCall;
        request.tools = Some(guidellm_schemas::default_synthetic_tools());
        let body = build_responses_body(&args, &request, &[]);
        assert_eq!(body["tools"][0]["name"], "get_data");
        assert!(body["tools"][0].get("function").is_none());
        assert!(body.get("max_output_tokens").is_none());

        let data = json!({
            "id": "resp_9",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "hi"}]
            }],
            "usage": {"input_tokens": 3, "output_tokens": 1}
        });
        let decoded = decode(&data);
        assert_eq!(decoded.text.as_deref(), Some("hi"));
        assert_eq!(decoded.response_id.as_deref(), Some("resp_9"));
        assert_eq!(decoded.usage.unwrap()["output_tokens"], 1);
    }

    /// Text deltas and the completed event finish the stream and carry usage.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn sse_text_and_completed() {
        assert!(sse_line("event: response.output_text.delta").is_none());
        let step = sse_line(r#"data: {"type":"response.output_text.delta","delta":"Hi"}"#).unwrap();
        assert_eq!(step.text_delta.as_deref(), Some("Hi"));
        assert!(!step.done);
        let done = sse_line(
            r#"data: {"type":"response.completed","response":{"id":"resp_2","usage":{"input_tokens":2,"output_tokens":1}}}"#,
        )
        .unwrap();
        assert!(done.done);
        assert_eq!(done.response_id.as_deref(), Some("resp_2"));
        assert_eq!(done.usage.unwrap()["input_tokens"], 2);
    }

    /// Failed and incomplete responses carry a terminal error; malformed JSON
    /// is a protocol error rather than an ignored line.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn sse_terminal_failures_and_malformed_json() {
        let failed =
            sse_line(r#"data: {"type":"response.failed","response":{"error":{"message":"boom"}}}"#)
                .unwrap();
        assert!(failed.done);
        assert_eq!(failed.error.as_deref(), Some("boom"));

        let incomplete = sse_line(
            r#"data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}"#,
        )
        .unwrap();
        assert!(incomplete.done);
        assert_eq!(
            incomplete.error.as_deref(),
            Some("response incomplete: max_output_tokens")
        );

        let malformed = sse_line("data: not-json").unwrap();
        assert!(malformed.done);
        assert!(malformed
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("malformed JSON"));
    }
}
