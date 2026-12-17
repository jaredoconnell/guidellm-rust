//! `/v1/audio/transcriptions` and `/v1/audio/translations` request/response.
//!
//! Both endpoints share one handler upstream: a multipart `file` part plus a
//! form body, and a JSON response whose top-level `text` is the transcript.

use bytes::Bytes;
use guidellm_config::OpenaiHttpBackendArgs;
use guidellm_schemas::GenerationRequest;
use serde_json::{json, Map, Value};

use super::{Decoded, UsageStyle};
use crate::openai::apply_extras_body;
use crate::{BackendError, HistoryMessage};

/// In-memory audio file attached to a transcription multipart request.
#[derive(Debug, Clone)]
pub(crate) struct AudioUpload {
    pub file_name: String,
    pub data: Bytes,
    pub content_type: Option<String>,
}

/// Build the multipart form fields and the audio file upload.
pub(crate) fn build_audio_transcription_body(
    args: &OpenaiHttpBackendArgs,
    request: &GenerationRequest,
    history: &[HistoryMessage],
) -> Result<(Value, AudioUpload), BackendError> {
    if !history.is_empty() {
        return Err(BackendError::Other(
            "AudioRequestHandler does not support multiturn.".into(),
        ));
    }
    let [audio] = request.audio.as_slice() else {
        return Err(BackendError::Other(format!(
            "GenerativeAudioTranscriptionRequestFormatter expects exactly one audio column, \
             but got {}.",
            request.audio.len()
        )));
    };

    let mut body = Map::new();
    if !args.model.is_empty() {
        body.insert("model".into(), json!(args.model));
    }
    // File-upload endpoints use flattened stream options instead of the chat
    // `stream_options` object. Extras merge last so they can override these.
    if args.stream {
        body.insert("stream".into(), json!(true));
        body.insert("stream_include_usage".into(), json!(true));
        body.insert("stream_continuous_usage_stats".into(), json!(true));
    }
    apply_extras_body(&mut body, args.extras.as_ref());

    let file_name = audio
        .file_name
        .as_deref()
        .filter(|name| !name.is_empty())
        .unwrap_or("audio_input")
        .to_string();
    let upload = AudioUpload {
        file_name,
        data: audio.data.clone(),
        content_type: audio.mimetype.clone(),
    };
    Ok((Value::Object(body), upload))
}

/// Decode a non-streamed transcription/translation JSON response.
///
/// `text` is kept even when empty: an empty transcript is a valid result.
/// Per-request `metrics` are ignored, matching upstream's audio compiler.
pub(crate) fn decode_audio(data: &Value) -> Decoded {
    Decoded {
        text: data.get("text").and_then(Value::as_str).map(str::to_string),
        reasoning: None,
        tool_calls: None,
        response_id: data.get("id").and_then(Value::as_str).map(str::to_string),
        usage: data.get("usage").filter(|value| !value.is_null()).cloned(),
        response_metrics: None,
        usage_style: UsageStyle::Transcription,
        audio_events: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use guidellm_schemas::AudioInput;

    fn request_with(audio: Vec<AudioInput>) -> GenerationRequest {
        let mut request = GenerationRequest::new("", 0, None);
        request.text = None;
        request.audio = audio;
        request
    }

    fn audio(data: &'static [u8], file_name: Option<&str>, mimetype: Option<&str>) -> AudioInput {
        AudioInput {
            data: Bytes::from_static(data),
            format: "wav".into(),
            file_name: file_name.map(str::to_string),
            mimetype: mimetype.map(str::to_string),
            ..Default::default()
        }
    }

    /// Transcription bodies carry the model and flattened stream options.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn body_includes_model_and_flattened_stream_flags() {
        let args = OpenaiHttpBackendArgs {
            model: "whisper".into(),
            stream: true,
            ..Default::default()
        };
        let request = request_with(vec![audio(b"wave", Some("clip.wav"), Some("audio/wav"))]);
        let (body, upload) = build_audio_transcription_body(&args, &request, &[]).expect("body");
        assert_eq!(body["model"], "whisper");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_include_usage"], true);
        assert_eq!(body["stream_continuous_usage_stats"], true);
        assert_eq!(upload.file_name, "clip.wav");
        assert_eq!(upload.data, Bytes::from_static(b"wave"));
        assert_eq!(upload.content_type.as_deref(), Some("audio/wav"));
    }

    /// Non-streaming bodies omit every stream key.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn body_omits_stream_flags_when_not_streaming() {
        let args = OpenaiHttpBackendArgs {
            model: "whisper".into(),
            stream: false,
            ..Default::default()
        };
        let request = request_with(vec![audio(b"wave", None, None)]);
        let (body, _) = build_audio_transcription_body(&args, &request, &[]).expect("body");
        assert!(body.get("stream").is_none());
        assert!(body.get("stream_include_usage").is_none());
        assert!(body.get("stream_continuous_usage_stats").is_none());
    }

    /// Missing and empty file names fall back to `audio_input`; extras merge
    /// into the body but cannot contribute files.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn body_merges_extras_and_defaults_file_name() {
        let args = OpenaiHttpBackendArgs {
            model: "whisper".into(),
            stream: true,
            extras: Some(guidellm_schemas::GenerationRequestArguments {
                body: Some(
                    serde_json::json!({"language": "en"})
                        .as_object()
                        .cloned()
                        .unwrap(),
                ),
                files: Some(
                    serde_json::json!({"other": "value"})
                        .as_object()
                        .cloned()
                        .unwrap(),
                ),
                ..Default::default()
            }),
            ..Default::default()
        };
        for file_name in [None, Some("")] {
            let request = request_with(vec![audio(b"wave", file_name, Some("audio/wav"))]);
            let (body, upload) =
                build_audio_transcription_body(&args, &request, &[]).expect("body");
            assert_eq!(body["language"], "en");
            assert_eq!(upload.file_name, "audio_input");
        }
    }

    /// Exactly one audio input is required.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn body_requires_exactly_one_audio_input() {
        let args = OpenaiHttpBackendArgs::default();
        let empty = request_with(Vec::new());
        let error = build_audio_transcription_body(&args, &empty, &[]).unwrap_err();
        assert!(error
            .to_string()
            .contains("expects exactly one audio column"));

        let two = request_with(vec![audio(b"one", None, None), audio(b"two", None, None)]);
        let error = build_audio_transcription_body(&args, &two, &[]).unwrap_err();
        assert!(error.to_string().contains("but got 2"));
    }

    /// Audio endpoints reject conversation history.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn body_rejects_multiturn_history() {
        let args = OpenaiHttpBackendArgs::default();
        let request = request_with(vec![audio(b"wave", None, None)]);
        let history = [HistoryMessage {
            role: "user".into(),
            content: "previous".into(),
            ..Default::default()
        }];
        let error = build_audio_transcription_body(&args, &request, &history).unwrap_err();
        assert!(error.to_string().contains("does not support multiturn"));
    }

    /// Decoding preserves an empty transcript and reads `id`/`usage`.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn decode_preserves_empty_text() {
        let decoded = decode_audio(&serde_json::json!({
            "id": "tr-1",
            "text": "",
            "usage": {"prompt_tokens": 3}
        }));
        assert_eq!(decoded.text.as_deref(), Some(""));
        assert_eq!(decoded.response_id.as_deref(), Some("tr-1"));
        assert_eq!(decoded.usage.as_ref().unwrap()["prompt_tokens"], 3);
        assert_eq!(decoded.usage_style, UsageStyle::Transcription);
        assert!(decoded.response_metrics.is_none());
    }

    /// A response without `text` decodes to `None`.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn decode_missing_text_is_none() {
        let decoded = decode_audio(&serde_json::json!({"usage": {}}));
        assert!(decoded.text.is_none());
    }
}
