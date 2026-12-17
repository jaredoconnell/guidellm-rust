//! Round trips against the in-process mock server.

use guidellm_backend::{Backend, OpenaiHttpBackend};
use guidellm_config::{OpenaiHttpBackendArgs, RequestFormat};
use guidellm_mock_server::{serve_listener, MockServerConfig};
use guidellm_schemas::{AudioInput, GenerationRequest, RequestInfo, RequestStatus};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

async fn spawn() -> String {
    spawn_with(MockServerConfig {
        ttft_ms: 0.0,
        ttft_ms_std: 0.0,
        itl_ms: 0.0,
        itl_ms_std: 0.0,
        output_tokens: 2,
        output_tokens_std: 0.0,
        ..MockServerConfig::default()
    })
    .await
}

async fn spawn_with(config: MockServerConfig) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        serve_listener(config, listener).await.unwrap();
    });
    format!("http://{addr}")
}

fn backend(target: String, format: RequestFormat, stream: bool) -> OpenaiHttpBackend {
    OpenaiHttpBackend::new(OpenaiHttpBackendArgs {
        target,
        model: "mock".into(),
        request_format: format,
        validate_backend: false,
        stream,
        http2: false,
        timeout: Some(5.0),
        ..Default::default()
    })
}

async fn resolve(
    backend: &mut OpenaiHttpBackend,
    request: &GenerationRequest,
) -> guidellm_backend::ResolveOutcome {
    backend.process_startup().await.unwrap();
    backend
        .resolve(
            request,
            RequestInfo::default(),
            &[],
            CancellationToken::new(),
        )
        .await
        .unwrap()
}

/// Responses, embeddings, and pooling each complete against the mock server.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn mock_round_trip_each_format() {
    let base = spawn().await;

    let mut responses = backend(base.clone(), RequestFormat::Responses, false);
    let outcome = resolve(&mut responses, &GenerationRequest::new("hello", 1, Some(2))).await;
    assert_eq!(outcome.info.status, RequestStatus::Completed);
    assert!(outcome.response.text.as_deref().unwrap_or("").contains('x'));
    assert!(outcome.response.output_metrics.text_tokens.unwrap_or(0) > 0);

    let mut embeddings = backend(base.clone(), RequestFormat::Embeddings, true);
    let outcome = resolve(&mut embeddings, &GenerationRequest::new("hello", 1, None)).await;
    assert_eq!(outcome.info.status, RequestStatus::Completed);
    assert!(outcome.response.text.is_none());
    assert!(outcome.response.input_metrics.text_tokens.unwrap_or(0) > 0);
    assert!(outcome.response.output_metrics.text_tokens.is_none());
    let args = outcome.request_args.unwrap();
    assert!(args.contains("\"stream\":false") || !args.contains("\"stream\":true"));

    let mut pooling = backend(base, RequestFormat::Pooling, false);
    let mut request = GenerationRequest::new("", 0, None);
    request.text = None;
    request.pooling = Some(serde_json::json!({
        "data": {"data": "https://example.com/a.tif", "data_format": "url"},
        "priority": 0
    }));
    let outcome = resolve(&mut pooling, &request).await;
    assert_eq!(outcome.info.status, RequestStatus::Completed);
    assert!(outcome.response.text.is_none());
    assert!(outcome.response.output_metrics.text_tokens.is_none());
}

/// The mock server's TTFT pacing is included in the measured TTFT.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn ttft_includes_mock_server_pacing() {
    let base = spawn_with(MockServerConfig {
        ttft_ms: 200.0,
        ttft_ms_std: 0.0,
        itl_ms: 0.0,
        itl_ms_std: 0.0,
        output_tokens: 2,
        output_tokens_std: 0.0,
        ..MockServerConfig::default()
    })
    .await;
    let mut chat = backend(base, RequestFormat::ChatCompletions, true);
    let outcome = resolve(&mut chat, &GenerationRequest::new("hello", 1, Some(2))).await;
    assert_eq!(outcome.info.status, RequestStatus::Completed);
    let start = outcome.info.timings.request_start.unwrap();
    let first = outcome.info.timings.first_token_iteration.unwrap();
    assert!(
        first - start >= 0.15,
        "expected mock-server TTFT pacing in TTFT, got {:.3}s",
        first - start
    );
    assert!(start >= outcome.info.timings.resolve_start.unwrap());
}

/// Audio transcription and translation uploads round trip through the mock.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn mock_round_trip_audio_transcription_and_translation() {
    let base = spawn().await;
    for format in [
        RequestFormat::AudioTranscriptions,
        RequestFormat::AudioTranslations,
    ] {
        let mut backend = backend(base.clone(), format, false);
        let mut request = GenerationRequest::new("", 0, None);
        request.text = None;
        request.audio = vec![AudioInput {
            data: bytes::Bytes::from_static(b"RIFF...."),
            format: "wav".into(),
            file_name: Some("clip.wav".into()),
            mimetype: Some("audio/wav".into()),
            audio_seconds: Some(1.0),
            audio_bytes: Some(8),
            ..Default::default()
        }];
        let outcome = resolve(&mut backend, &request).await;
        assert_eq!(outcome.info.status, RequestStatus::Completed);
        assert_eq!(outcome.response.text.as_deref(), Some("mock"));
        assert_eq!(
            outcome.response.input_metrics.unclassified_total_tokens,
            Some(1)
        );
        assert_eq!(outcome.response.output_metrics.text_tokens, Some(1));

        let args: serde_json::Value =
            serde_json::from_str(outcome.request_args.as_deref().expect("args")).expect("json");
        assert_eq!(args["body"]["model"], "mock");
        assert_eq!(args["files"]["file"][0], "clip.wav");
        assert_eq!(args["files"]["file"][2], "audio/wav");
    }
}
