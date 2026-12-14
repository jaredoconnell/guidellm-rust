//! `/v1/embeddings` body and non-streaming decode.

use guidellm_config::OpenaiHttpBackendArgs;
use guidellm_schemas::GenerationRequest;
use serde_json::{json, Map, Value};

use super::{Decoded, UsageStyle};
use crate::openai::apply_extras_body;

pub(crate) fn build_embeddings_body(
    args: &OpenaiHttpBackendArgs,
    request: &GenerationRequest,
) -> Value {
    let mut body = Map::new();
    if !args.model.is_empty() {
        body.insert("model".into(), json!(args.model));
    }
    if let Some(text) = &request.text {
        body.insert("input".into(), json!(text));
    } else {
        body.insert("input".into(), json!(""));
    }
    // Extras merge after the generated input (upstream embeddings handler).
    apply_extras_body(&mut body, args.extras.as_ref());
    Value::Object(body)
}

pub(crate) fn decode(data: &Value) -> Decoded {
    Decoded {
        text: None,
        reasoning: None,
        tool_calls: None,
        response_id: None,
        usage: data.get("usage").filter(|v| !v.is_null()).cloned(),
        response_metrics: None,
        usage_style: UsageStyle::Embeddings,
        audio_events: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Embeddings send a string `input` and never a stream flag.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn embeddings_body_is_input_string() {
        let args = OpenaiHttpBackendArgs {
            model: "embed".into(),
            stream: true,
            ..Default::default()
        };
        let request = GenerationRequest::new("hello world", 2, None);
        let body = build_embeddings_body(&args, &request);
        assert_eq!(body["model"], "embed");
        assert_eq!(body["input"], "hello world");
        assert!(body.get("stream").is_none());
    }

    /// Only prompt tokens are kept from an embeddings usage object.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn embeddings_decode_is_prompt_only() {
        let data = json!({"usage": {"prompt_tokens": 12, "total_tokens": 12}});
        let decoded = decode(&data);
        assert!(decoded.text.is_none());
        assert_eq!(decoded.usage_style, UsageStyle::Embeddings);
        assert_eq!(decoded.usage.unwrap()["prompt_tokens"], 12);
    }
}
