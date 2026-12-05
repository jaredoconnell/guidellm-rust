//! On-the-wire routes and `extras` behavior.
//!
//! ## WRITTEN BY AI ##

use std::sync::{Arc, Mutex};

use guidellm_backend::{Backend, OpenaiHttpBackend};
use guidellm_config::OpenaiHttpBackendArgs;
use guidellm_schemas::{GenerationRequest, GenerationRequestArguments, RequestInfo, RequestStatus};
use serde_json::{json, Map, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

fn http_response(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

fn map(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

/// Serve exactly one request, recording its raw bytes.
async fn capture_server(response: String) -> (String, Arc<Mutex<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(String::new()));
    let sink = Arc::clone(&captured);
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept");
        let mut buffer = vec![0u8; 8192];
        let read = socket.read(&mut buffer).await.unwrap_or(0);
        *sink.lock().expect("lock") = String::from_utf8_lossy(&buffer[..read]).to_string();
        let _ = socket.write_all(response.as_bytes()).await;
        let _ = socket.flush().await;
    });
    (format!("http://{addr}"), captured)
}

/// Health validation GETs `/health` with extras params/headers; user
/// `Authorization` overrides the bearer key.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn health_uses_health_route_and_extras() {
    let (target, captured) = capture_server(http_response("{}")).await;
    let args = OpenaiHttpBackendArgs {
        target,
        model: "m".into(),
        validate_backend: true,
        http2: false,
        api_key: Some("secret".into()),
        extras: Some(GenerationRequestArguments {
            headers: Some(map(json!({
                "x-extra": "1",
                "Authorization": "Bearer user"
            }))),
            params: Some(map(json!({"probe": "1"}))),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut backend = OpenaiHttpBackend::new(args);
    backend.process_startup().await.expect("startup");
    backend.validate().await.expect("validate");

    let text = captured.lock().expect("lock").clone();
    let request_line = text.lines().next().expect("request line");
    assert!(
        request_line.starts_with("GET /health?probe=1"),
        "{request_line}"
    );
    let lower = text.to_ascii_lowercase();
    assert!(lower.contains("authorization: bearer user"), "{text}");
    assert!(!lower.contains("bearer secret"), "{text}");
    assert!(lower.contains("x-extra: 1"), "{text}");
}

/// Custom `api_routes` redirect the health check.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn custom_api_routes_redirect_health() {
    let (target, captured) = capture_server(http_response("{}")).await;
    let args: OpenaiHttpBackendArgs = serde_json::from_value(json!({
        "target": target,
        "model": "m",
        "validate_backend": true,
        "http2": false,
        "api_routes": {"/health": "/ready"}
    }))
    .expect("config");
    let mut backend = OpenaiHttpBackend::new(args);
    backend.process_startup().await.expect("startup");
    backend.validate().await.expect("validate");

    let text = captured.lock().expect("lock").clone();
    let request_line = text.lines().next().expect("request line");
    assert!(request_line.starts_with("GET /ready "), "{request_line}");
}

/// Model discovery GETs the models route with extras params.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn models_route_uses_extras() {
    let (target, captured) = capture_server(http_response(r#"{"data": [{"id": "m"}]}"#)).await;
    let args = OpenaiHttpBackendArgs {
        target,
        model: String::new(),
        http2: false,
        extras: Some(GenerationRequestArguments {
            params: Some(map(json!({"probe": "1"}))),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut backend = OpenaiHttpBackend::new(args);
    backend.process_startup().await.expect("startup");
    assert_eq!(
        backend.discover_model().await.expect("discover"),
        Some("m".to_string())
    );

    let text = captured.lock().expect("lock").clone();
    let request_line = text.lines().next().expect("request line");
    assert!(
        request_line.starts_with("GET /v1/models?probe=1"),
        "{request_line}"
    );
}

/// Generation honors extras method/params/headers.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn generation_uses_extras_method_params_and_headers() {
    let chat = concat!(
        r#"{"choices":[{"index":0,"message":{"content":"hi"},"finish_reason":"stop"}],"#,
        r#""usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#
    );
    let (target, captured) = capture_server(http_response(chat)).await;
    let args = OpenaiHttpBackendArgs {
        target,
        model: "m".into(),
        stream: false,
        http2: false,
        extras: Some(GenerationRequestArguments {
            method: Some("PUT".into()),
            stream: Some(false),
            headers: Some(map(json!({"x-gen": "1"}))),
            params: Some(map(json!({"q": "1"}))),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut backend = OpenaiHttpBackend::new(args);
    backend.process_startup().await.expect("startup");

    let request = GenerationRequest::new("hi", 1, Some(1));
    let info: RequestInfo = serde_json::from_value(json!({})).expect("request info");
    let outcome = backend
        .resolve(&request, info, &[], CancellationToken::new())
        .await
        .expect("resolve");
    assert_eq!(outcome.info.status, RequestStatus::Completed);

    let text = captured.lock().expect("lock").clone();
    let request_line = text.lines().next().expect("request line");
    assert!(
        request_line.starts_with("PUT /v1/chat/completions?q=1"),
        "{request_line}"
    );
    assert!(text.to_ascii_lowercase().contains("x-gen: 1"), "{text}");
}
