//! `/pooling` body. Responses are non-text, so decoding does not require chat choices.

use guidellm_config::OpenaiHttpBackendArgs;
use guidellm_schemas::GenerationRequest;
use serde_json::{json, Map, Value};

use super::{Decoded, UsageStyle};
use crate::openai::{apply_extras_body, effective_stream};

pub(crate) fn build_pooling_body(
    args: &OpenaiHttpBackendArgs,
    request: &GenerationRequest,
) -> Value {
    let mut body = Map::new();
    if !args.model.is_empty() {
        body.insert("model".into(), json!(args.model));
    }
    if effective_stream(args) {
        body.insert("stream".into(), json!(true));
        body.insert(
            "stream_options".into(),
            json!({
                "include_usage": true,
                "continuous_usage_stats": true,
            }),
        );
    }
    // Extras merge after model/stream and before the pooling data fields.
    apply_extras_body(&mut body, args.extras.as_ref());
    if let Some(entry) = request.pooling.as_ref().and_then(Value::as_object) {
        if let Some(data) = entry.get("data") {
            body.insert("data".into(), data.clone());
        }
        if let Some(priority) = entry.get("priority") {
            body.insert("priority".into(), priority.clone());
        }
    }
    Value::Object(body)
}

pub(crate) fn decode(data: &Value) -> Decoded {
    Decoded {
        text: None,
        reasoning: None,
        tool_calls: None,
        response_id: data.get("id").and_then(Value::as_str).map(str::to_string),
        usage: data.get("usage").filter(|v| !v.is_null()).cloned(),
        response_metrics: data.get("metrics").filter(|v| !v.is_null()).cloned(),
        usage_style: UsageStyle::Chat,
        audio_events: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pooling copies nested `data` and optional `priority`.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn pooling_body_copies_data_and_priority() {
        let args = OpenaiHttpBackendArgs {
            model: "prithvi".into(),
            stream: false,
            ..Default::default()
        };
        let mut request = GenerationRequest::new("", 0, None);
        request.text = None;
        request.pooling = Some(json!({
            "data": {"data": "https://example.com/a.tif", "data_format": "url"},
            "priority": 0
        }));
        let body = build_pooling_body(&args, &request);
        assert_eq!(body["model"], "prithvi");
        assert_eq!(body["data"]["data_format"], "url");
        assert_eq!(body["priority"], 0);
        assert!(body.get("stream").is_none());
    }
}
