//! Full SSE success and HTTP error mapping.

use std::time::Duration;

use guidellm_backend::{Backend, BackendError, OpenaiHttpBackend};
use guidellm_config::{OpenaiHttpBackendArgs, RequestFormat};
use guidellm_schemas::{GenerationRequest, RequestInfo, RequestStatus};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

async fn serve(status_and_body: &'static str) -> String {
    serve_after(Duration::ZERO, status_and_body).await
}

async fn serve_after(delay: Duration, status_and_body: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await;
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        let _ = socket.write_all(status_and_body.as_bytes()).await;
    });
    format!("http://{addr}")
}

fn leak(raw: String) -> &'static str {
    Box::leak(raw.into_boxed_str())
}

/// Serve a chunked SSE response, flushing each body chunk separately so tests
/// can force TCP/tokenizer splits inside multi-byte characters.
async fn serve_chunks(chunks: Vec<Vec<u8>>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await;
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        for chunk in chunks {
            socket
                .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                .await
                .unwrap();
            socket.write_all(&chunk).await.unwrap();
            socket.write_all(b"\r\n").await.unwrap();
            socket.flush().await.unwrap();
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        socket.write_all(b"0\r\n\r\n").await.unwrap();
    });
    format!("http://{addr}")
}

fn http_sse(payload: &str) -> &'static str {
    leak(format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    ))
}

fn http_json(body: &str) -> &'static str {
    leak(format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    ))
}

fn backend(target: String) -> OpenaiHttpBackend {
    backend_with(target, RequestFormat::ChatCompletions, true)
}

fn backend_with(target: String, format: RequestFormat, stream: bool) -> OpenaiHttpBackend {
    let args = OpenaiHttpBackendArgs {
        target,
        model: "test".into(),
        request_format: format,
        validate_backend: false,
        stream,
        http2: false,
        timeout: Some(5.0),
        ..Default::default()
    };
    OpenaiHttpBackend::new(args)
}

async fn resolve(backend: &mut OpenaiHttpBackend) -> guidellm_backend::ResolveOutcome {
    backend
        .resolve(
            &GenerationRequest::new("q", 2, Some(1)),
            RequestInfo::default(),
            &[],
            CancellationToken::new(),
        )
        .await
        .unwrap()
}

/// A completed SSE stream yields Completed and usage tokens.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn sse_done_is_completed() {
    let payload = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
    let target = serve(http_sse(payload)).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Completed);
    assert_eq!(outcome.response.output_metrics.text_tokens, Some(1));
    assert_eq!(outcome.response.text.as_deref(), Some("Hi"));
}

/// A multi-byte character split across network chunks is preserved.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn split_multibyte_utf8_is_preserved() {
    let line = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Héllo\"}}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n";
    let done = "data: [DONE]\n\n";
    let mut bytes = line.as_bytes().to_vec();
    bytes.extend_from_slice(done.as_bytes());
    // Split between the two bytes of `é` (0xC3 0xA9).
    let split = line.find('é').unwrap() + 1;
    let target = serve_chunks(vec![bytes[..split].to_vec(), bytes[split..].to_vec()]).await;

    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Completed);
    assert_eq!(outcome.response.text.as_deref(), Some("Héllo"));
}

/// A stream that stops without `[DONE]` or `finish_reason` is errored.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn stream_without_terminal_event_is_errored() {
    let payload = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n";
    let target = serve(http_sse(payload)).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    assert!(outcome
        .info
        .error
        .unwrap_or_default()
        .contains("terminal event"));
}

/// `finish_reason` alone is accepted as a terminal event.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn finish_reason_is_a_terminal_event() {
    let payload = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"finish_reason\":\"stop\"}]}\n\n";
    let target = serve(http_sse(payload)).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Completed);
}

/// HTTP 500 becomes an errored backend result and keeps the response body.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn http_500_is_error() {
    let raw = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\n\r\nfail";
    let target = serve(raw).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    let error = outcome.info.error.unwrap_or_default();
    assert!(error.contains("500"), "{error}");
    assert!(error.contains("\nResponse body: fail"), "{error}");
}

/// A non-streamed status error keeps the response body.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn nonstream_http_500_keeps_response_body() {
    let raw = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\n\r\nboom";
    let target = serve(raw).await;
    let mut backend = backend_with(target, RequestFormat::ChatCompletions, false);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    let error = outcome.info.error.unwrap_or_default();
    assert!(error.contains("500"), "{error}");
    assert!(error.contains("\nResponse body: boom"), "{error}");
}

/// Backend validation failures use the fixed upstream message but keep the
/// response detail for logs.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn validation_error_keeps_response_body() {
    let raw = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 9\r\n\r\nnot ready";
    let target = serve(raw).await;
    let mut backend = OpenaiHttpBackend::new(OpenaiHttpBackendArgs {
        target,
        model: "test".into(),
        validate_backend: true,
        http2: false,
        ..Default::default()
    });
    backend.process_startup().await.unwrap();
    let error = backend.validate().await.unwrap_err();
    assert_eq!(
        error.to_string(),
        "Backend validation request failed. Could not connect to the server \
         or validate the backend configuration."
    );
    let BackendError::ValidationFailed { detail } = error else {
        panic!("expected ValidationFailed, got {error:?}");
    };
    assert!(detail.contains("Service Unavailable"), "{detail}");
    assert!(detail.contains("\nResponse body: not ready"), "{detail}");
}

/// A streamed response with more than one choice is rejected.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn multiple_choices_stream_is_errored() {
    let payload = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}},{\"index\":1,\"delta\":{\"content\":\"b\"}}]}\n\n",
        "data: [DONE]\n\n",
    );
    let target = serve(http_sse(payload)).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    assert_eq!(
        outcome.info.error.as_deref(),
        Some("Multiple completion choices are not supported")
    );
}

/// A streamed choice with a non-zero index is rejected.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn choice_index_nonzero_stream_is_errored() {
    let payload = concat!(
        "data: {\"choices\":[{\"index\":1,\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: [DONE]\n\n",
    );
    let target = serve(http_sse(payload)).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    assert_eq!(
        outcome.info.error.as_deref(),
        Some("Multiple completion choices are not supported")
    );
}

/// A non-streamed chat response with two choices is rejected.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn multiple_choices_nonstream_chat_is_errored() {
    let body = r#"{"choices":[{"index":0,"message":{"content":"a"}},{"index":1,"message":{"content":"b"}}]}"#;
    let target = serve(http_json(body)).await;
    let mut backend = backend_with(target, RequestFormat::ChatCompletions, false);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    assert_eq!(
        outcome.info.error.as_deref(),
        Some("Multiple completion choices are not supported")
    );
}

/// A non-streamed legacy completion with a non-zero index is rejected.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn choice_index_nonzero_nonstream_completions_is_errored() {
    let body = r#"{"choices":[{"index":1,"text":"a"}]}"#;
    let target = serve(http_json(body)).await;
    let mut backend = backend_with(target, RequestFormat::Completions, false);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    assert_eq!(
        outcome.info.error.as_deref(),
        Some("Multiple completion choices are not supported")
    );
}

/// Request timing starts before response headers, so pre-header server think
/// time is included in TTFT.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn delayed_headers_are_included_in_ttft() {
    let payload =
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: [DONE]\n\n";
    let target = serve_after(Duration::from_millis(200), http_sse(payload)).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Completed);
    let start = outcome.info.timings.request_start.unwrap();
    let first = outcome.info.timings.first_token_iteration.unwrap();
    assert!(
        first - start >= 0.15,
        "expected header delay in TTFT, got {:.3}s",
        first - start
    );
    assert!(start >= outcome.info.timings.resolve_start.unwrap());
}

/// A non-success body larger than the error cap is truncated.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn oversized_error_body_is_truncated() {
    let body = "x".repeat(5000);
    let response = leak(format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    ));
    let target = serve(response).await;
    let mut backend = backend_with(target, RequestFormat::ChatCompletions, false);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    let error = outcome.info.error.unwrap_or_default();
    assert!(error.contains("Server error '500"), "{error}");
    assert!(error.contains("Response body: xxx"), "{error}");
    assert!(
        error.len() < 1200,
        "error body was not truncated: {} bytes",
        error.len()
    );
}

/// Serve a non-success status with a partial body, then stall.
async fn serve_partial_error_body() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await;
        socket
            .write_all(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4096\r\nConnection: close\r\n\r\npartial",
            )
            .await
            .unwrap();
        socket.flush().await.unwrap();
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    format!("http://{addr}")
}

/// Cancelling while a non-success streaming body is still arriving reports
/// Cancelled rather than waiting for the body or timing out.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn cancel_during_error_body_read_is_cancelled() {
    let target = serve_partial_error_body().await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let cancel = CancellationToken::new();
    let cancel_c = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        cancel_c.cancel();
    });
    let outcome = backend
        .resolve(
            &GenerationRequest::new("q", 2, Some(1)),
            RequestInfo::default(),
            &[],
            cancel,
        )
        .await
        .unwrap();
    assert_eq!(outcome.info.status, RequestStatus::Cancelled);
}

/// Serve one chunked SSE body chunk, then stall so the test can cancel.
async fn serve_chunk_then_stall(chunk: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await;
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        socket
            .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
            .await
            .unwrap();
        socket.write_all(&chunk).await.unwrap();
        socket.write_all(b"\r\n").await.unwrap();
        socket.flush().await.unwrap();
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    format!("http://{addr}")
}

/// Cancelling while the backend is mid multi-byte character reports Cancelled,
/// not a UTF-8 contract error.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn cancel_mid_utf8_character_is_cancelled() {
    let mut chunk = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"".to_vec();
    chunk.push(0xc3); // first byte of a two-byte character, no newline yet
    let target = serve_chunk_then_stall(chunk).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let cancel = CancellationToken::new();
    let cancel_c = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        cancel_c.cancel();
    });
    let outcome = backend
        .resolve(
            &GenerationRequest::new("q", 2, Some(1)),
            RequestInfo::default(),
            &[],
            cancel,
        )
        .await
        .unwrap();
    assert_eq!(outcome.info.status, RequestStatus::Cancelled);
    assert!(outcome.info.error.is_none(), "{:?}", outcome.info.error);
}

/// A natural end that truncates a multi-byte character is still errored.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn truncated_utf8_at_eof_is_errored() {
    let mut chunk = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"".to_vec();
    chunk.push(0xc3);
    let target = serve_chunks(vec![chunk]).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = resolve(&mut backend).await;
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    let error = outcome.info.error.unwrap_or_default();
    assert!(error.contains("not valid UTF-8"), "{error}");
}

/// Python-tolerated timeout values do not panic during client construction.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn extreme_timeouts_do_not_panic_on_startup() {
    let args = OpenaiHttpBackendArgs {
        target: "http://127.0.0.1:1".into(),
        model: "test".into(),
        validate_backend: false,
        stream: true,
        http2: false,
        timeout: Some(-1.0),
        timeout_connect: Some(1e30),
        ..Default::default()
    };
    let mut backend = OpenaiHttpBackend::new(args);
    backend.process_startup().await.unwrap();
    backend.process_shutdown().await.unwrap();
}
