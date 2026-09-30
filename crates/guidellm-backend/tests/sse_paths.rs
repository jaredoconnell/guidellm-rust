//! Full SSE success and HTTP error mapping.

use guidellm_backend::{Backend, OpenaiHttpBackend};
use guidellm_config::OpenaiHttpBackendArgs;
use guidellm_schemas::{GenerationRequest, RequestInfo, RequestStatus};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

async fn serve(status_and_body: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await;
        let _ = socket.write_all(status_and_body.as_bytes()).await;
    });
    format!("http://{addr}")
}

fn backend(target: String) -> OpenaiHttpBackend {
    let args = OpenaiHttpBackendArgs {
        target,
        model: "test".into(),
        request_format: guidellm_config::RequestFormat::ChatCompletions,
        validate_backend: false,
        stream: true,
        http2: false,
        timeout: Some(5.0),
        ..Default::default()
    };
    OpenaiHttpBackend::new(args)
}

/// A completed SSE stream yields Completed and usage tokens.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn sse_done_is_completed() {
    let body = concat!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 180\r\n\r\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\n",
        "data: [DONE]\n\n",
    );
    // Content-Length must match; build it exactly.
    let payload = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
    let raw = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let leaked: &'static str = Box::leak(raw.into_boxed_str());
    let target = serve(leaked).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = backend
        .resolve(
            &GenerationRequest::new("q", 2, Some(1)),
            RequestInfo::default(),
            &[],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(outcome.info.status, RequestStatus::Completed);
    assert_eq!(outcome.response.output_metrics.text_tokens, Some(1));
    assert_eq!(outcome.response.text.as_deref(), Some("Hi"));
    let _ = body;
}

/// HTTP 500 becomes an errored backend result.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn http_500_is_error() {
    let raw = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\n\r\nfail";
    let target = serve(raw).await;
    let mut backend = backend(target);
    backend.process_startup().await.unwrap();
    let outcome = backend
        .resolve(
            &GenerationRequest::new("q", 2, Some(1)),
            RequestInfo::default(),
            &[],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(outcome.info.status, RequestStatus::Errored);
    assert!(outcome.info.error.unwrap_or_default().contains("500"));
}
