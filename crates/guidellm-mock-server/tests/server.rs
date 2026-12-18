use std::time::{Duration, Instant};

use guidellm_mock_server::{serve_listener, MockServerConfig};
use tokio::net::TcpListener;

fn fast_config() -> MockServerConfig {
    MockServerConfig {
        ttft_ms: 0.0,
        ttft_ms_std: 0.0,
        itl_ms: 0.0,
        itl_ms_std: 0.0,
        output_tokens: 128,
        output_tokens_std: 0.0,
        ..MockServerConfig::default()
    }
}

async fn spawn_server(config: MockServerConfig) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        serve_listener(config, listener).await.unwrap();
    });
    format!("http://{addr}")
}

/// Zero-delay chat stream emits one frame per token, usage, and DONE.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn zero_delay_chat_stream_reports_usage() {
    let base = spawn_server(fast_config()).await;
    let client = reqwest::Client::new();
    let body = r#"{"stream":true,"max_tokens":3,"messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":true}}"#;
    let text = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert_eq!(text.matches("\"content\":\"x\"").count(), 3);
    assert!(text.contains("\"prompt_tokens\":1"));
    assert!(text.contains("\"completion_tokens\":3"));
    assert!(text.contains("data: [DONE]"));
}

/// Non-streaming completions honor max_tokens as a cap on the configured length.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn nonstreaming_completions_cap_at_max_tokens() {
    let base = spawn_server(fast_config()).await;
    let client = reqwest::Client::new();
    let body = r#"{"stream":false,"prompt":"hi there","max_tokens":2}"#;
    let text = client
        .post(format!("{base}/v1/completions"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed["choices"][0]["text"], "xx");
    assert_eq!(parsed["usage"]["completion_tokens"], 2);
    assert_eq!(parsed["usage"]["prompt_tokens"], 3);
}

/// Fixed-output chat requests emit exactly the requested token budget.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn fixed_output_chat_honors_requested_tokens() {
    let mut config = fast_config();
    config.output_tokens = 2;
    let base = spawn_server(config).await;
    let client = reqwest::Client::new();
    let body = r#"{"stream":false,"ignore_eos":true,"max_completion_tokens":5,"messages":[{"role":"user","content":"hi"}]}"#;
    let text = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed["choices"][0]["message"]["content"], "xxxxx");
    assert_eq!(parsed["usage"]["completion_tokens"], 5);
}

/// Fixed-output streams emit one frame per requested token, not per configured
/// default token.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn fixed_output_stream_honors_requested_tokens() {
    let mut config = fast_config();
    config.output_tokens = 2;
    let base = spawn_server(config).await;
    let client = reqwest::Client::new();
    let body = r#"{"stream":true,"ignore_eos":true,"max_completion_tokens":5,"messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":true}}"#;
    let text = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert_eq!(text.matches("\"content\":\"x\"").count(), 5);
    assert!(text.contains("\"completion_tokens\":5"));
}

/// Requests without `ignore_eos` still cap at the configured output length.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn non_fixed_chat_caps_at_config_output_tokens() {
    let mut config = fast_config();
    config.output_tokens = 2;
    let base = spawn_server(config).await;
    let client = reqwest::Client::new();
    let body =
        r#"{"stream":false,"max_completion_tokens":5,"messages":[{"role":"user","content":"hi"}]}"#;
    let text = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed["choices"][0]["message"]["content"], "xx");
    assert_eq!(parsed["usage"]["completion_tokens"], 2);
}

/// Generation requests after the configured limit return HTTP 500.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn fail_after_requests_returns_500() {
    let mut config = fast_config();
    config.fail_after_requests = Some(1);
    let base = spawn_server(config).await;
    let client = reqwest::Client::new();
    let body = r#"{"stream":false,"messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#;
    let first = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    assert!(first.status().is_success());
    let second = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(second.status(), reqwest::StatusCode::INTERNAL_SERVER_ERROR);
}

/// Paced streams report completion_tokens in usage matching max_tokens.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn paced_chat_stream_reports_usage_completion_tokens() {
    let mut config = fast_config();
    config.ttft_ms = 1.0;
    config.itl_ms = 1.0;
    let base = spawn_server(config).await;
    let client = reqwest::Client::new();
    let body = r#"{"stream":true,"max_tokens":4,"messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":true}}"#;
    let text = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert_eq!(text.matches("\"content\":\"x\"").count(), 4);
    assert!(text.contains("\"completion_tokens\":4"));
}

/// A non-zero time to first token is visible on a one-token stream.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn non_zero_ttft_is_visible() {
    let mut config = fast_config();
    config.ttft_ms = 200.0;
    config.output_tokens = 1;
    let base = spawn_server(config).await;
    let client = reqwest::Client::new();
    let started = Instant::now();
    let text = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(r#"{"stream":true,"max_tokens":1,"messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":true}}"#)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        started.elapsed() >= Duration::from_millis(100),
        "ttft was not applied"
    );
    assert!(text.contains("\"content\":\"x\""));
}

/// The models list exposes the configured model id.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn models_endpoint_returns_configured_id() {
    let mut config = fast_config();
    config.model = "unit-test-model".into();
    let base = spawn_server(config).await;
    let text = reqwest::get(format!("{base}/v1/models"))
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed["data"][0]["id"], "unit-test-model");
}
