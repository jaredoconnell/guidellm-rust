//! Integration coverage for cancel-safe streaming usage accounting.

use std::time::Duration;

use guidellm_backend::{Backend, OpenaiHttpBackend};
use guidellm_config::OpenaiHttpBackendArgs;
use guidellm_schemas::{GenerationRequest, RequestInfo, RequestStatus};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

async fn spawn_sse_server() -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await;
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n",
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: keep-alive\r\n\r\n{body}"
        );
        let _ = socket.write_all(resp.as_bytes()).await;
        let _ = socket.flush().await;
        // Stall so the client cancels before [DONE].
        tokio::time::sleep(Duration::from_secs(30)).await;
    });
    (format!("http://{addr}"), handle)
}

/// Cancel mid-stream must still surface last continuous_usage_stats tokens.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn cancel_compiles_partial_usage() {
    let (base, server) = spawn_sse_server().await;
    let args = OpenaiHttpBackendArgs {
        target: base,
        model: "test".into(),
        request_format: guidellm_config::RequestFormat::ChatCompletions,
        validate_backend: false,
        stream: true,
        http2: false,
        timeout: Some(5.0),
        ..Default::default()
    };
    let mut backend = OpenaiHttpBackend::new(args);
    backend.process_startup().await.unwrap();

    let request = GenerationRequest::new("hi", 2, Some(8));
    let info = RequestInfo::default();
    let cancel = CancellationToken::new();
    let cancel_c = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        cancel_c.cancel();
    });

    let outcome = backend.resolve(&request, info, &[], cancel).await.unwrap();
    assert_eq!(outcome.info.status, RequestStatus::Cancelled);
    assert_eq!(outcome.response.output_metrics.text_tokens, Some(2));
    assert_eq!(outcome.response.input_metrics.text_tokens, Some(10));
    assert!(outcome
        .response
        .text
        .as_deref()
        .unwrap_or("")
        .contains("Hello"));
    server.abort();
}
