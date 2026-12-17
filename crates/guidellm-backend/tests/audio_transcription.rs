//! Multipart upload and transcript response coverage for the audio endpoints.
//!
//! ## WRITTEN BY AI ##

use std::sync::{Arc, Mutex};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use guidellm_backend::{Backend, OpenaiHttpBackend};
use guidellm_config::{OpenaiHttpBackendArgs, RequestFormat};
use guidellm_schemas::{AudioInput, GenerationRequest, RequestInfo, RequestStatus};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

const AUDIO_BYTES: &[u8] = b"RIFFtest-audio-bytes";

fn backend(target: String, format: RequestFormat, stream: bool) -> OpenaiHttpBackend {
    OpenaiHttpBackend::new(OpenaiHttpBackendArgs {
        target,
        model: "whisper".into(),
        request_format: format,
        validate_backend: false,
        stream,
        http2: false,
        timeout: Some(5.0),
        ..Default::default()
    })
}

fn request() -> GenerationRequest {
    let mut request = GenerationRequest::new("", 0, None);
    request.text = None;
    request.audio = vec![AudioInput {
        data: bytes::Bytes::from_static(AUDIO_BYTES),
        format: "wav".into(),
        file_name: Some("clip.wav".into()),
        mimetype: Some("audio/wav".into()),
        audio_seconds: Some(1.0),
        audio_bytes: Some(AUDIO_BYTES.len() as u64),
        ..Default::default()
    }];
    request
}

async fn resolve(
    backend: &mut OpenaiHttpBackend,
    request: &GenerationRequest,
) -> guidellm_backend::ResolveOutcome {
    backend.process_startup().await.expect("startup");
    backend
        .resolve(
            request,
            RequestInfo::default(),
            &[],
            CancellationToken::new(),
        )
        .await
        .expect("resolve")
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Read one complete HTTP request (Content-Length or chunked) and return its
/// header text and decoded body.
async fn read_request(socket: &mut tokio::net::TcpStream) -> (String, Vec<u8>) {
    let mut received = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find(&received, b"\r\n\r\n") {
            break pos + 4;
        }
        let read = socket.read(&mut chunk).await.unwrap_or(0);
        if read == 0 {
            break received.len();
        }
        received.extend_from_slice(&chunk[..read]);
    };
    let headers = String::from_utf8_lossy(&received[..header_end]).to_string();
    let lower = headers.to_ascii_lowercase();
    let mut body = received[header_end..].to_vec();

    if let Some(line) = lower
        .lines()
        .find(|line| line.starts_with("content-length:"))
    {
        let length: usize = line
            .split(':')
            .nth(1)
            .unwrap_or("0")
            .trim()
            .parse()
            .unwrap_or(0);
        while body.len() < length {
            let read = socket.read(&mut chunk).await.unwrap_or(0);
            if read == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..read]);
        }
        body.truncate(length);
    } else if lower.contains("transfer-encoding: chunked") {
        let mut decoded = Vec::new();
        let mut cursor = 0;
        loop {
            let line_end = loop {
                if let Some(pos) = find(&body[cursor..], b"\r\n") {
                    break cursor + pos;
                }
                let read = socket.read(&mut chunk).await.unwrap_or(0);
                if read == 0 {
                    return (headers, decoded);
                }
                body.extend_from_slice(&chunk[..read]);
            };
            let size_text = String::from_utf8_lossy(&body[cursor..line_end]);
            let size = usize::from_str_radix(size_text.trim(), 16).unwrap_or(0);
            cursor = line_end + 2;
            if size == 0 {
                break;
            }
            while body.len() < cursor + size + 2 {
                let read = socket.read(&mut chunk).await.unwrap_or(0);
                if read == 0 {
                    return (headers, decoded);
                }
                body.extend_from_slice(&chunk[..read]);
            }
            decoded.extend_from_slice(&body[cursor..cursor + size]);
            cursor += size + 2;
        }
        body = decoded;
    }
    (headers, body)
}

/// Serve one request, recording its headers and body, then write `response`.
async fn capture_server(response: String) -> (String, Arc<Mutex<(String, Vec<u8>)>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new((String::new(), Vec::new())));
    let sink = Arc::clone(&captured);
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept");
        let request = read_request(&mut socket).await;
        *sink.lock().expect("lock") = request;
        let _ = socket.write_all(response.as_bytes()).await;
        let _ = socket.flush().await;
    });
    (format!("http://{addr}"), captured)
}

fn http_json(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

fn http_sse(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

/// Non-streaming audio requests upload a multipart file and record it in args.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn transcribes_with_multipart_upload() {
    let (target, captured) = capture_server(http_json(
        r#"{"id":"tr-1","text":"hello","usage":{"prompt_tokens":10,"completion_tokens":1}}"#,
    ))
    .await;
    let mut backend = backend(target, RequestFormat::AudioTranscriptions, false);
    let outcome = resolve(&mut backend, &request()).await;

    assert_eq!(outcome.info.status, RequestStatus::Completed);
    assert_eq!(outcome.response.text.as_deref(), Some("hello"));
    assert_eq!(
        outcome.response.input_metrics.unclassified_total_tokens,
        Some(10)
    );
    assert_eq!(outcome.response.output_metrics.text_tokens, Some(1));

    let (headers, body) = captured.lock().expect("lock").clone();
    assert!(headers.starts_with("POST /v1/audio/transcriptions HTTP/1.1"));
    assert!(headers.to_ascii_lowercase().contains("multipart/form-data"));
    let body_text = String::from_utf8_lossy(&body);
    assert!(body_text.contains("name=\"model\""), "{body_text}");
    assert!(body_text.contains("whisper"), "{body_text}");
    assert!(
        body_text.contains("name=\"file\"; filename=\"clip.wav\""),
        "{body_text}"
    );
    assert!(body_text
        .to_ascii_lowercase()
        .contains("content-type: audio/wav"));
    assert!(body.windows(AUDIO_BYTES.len()).any(|w| w == AUDIO_BYTES));

    let args: serde_json::Value =
        serde_json::from_str(outcome.request_args.as_deref().expect("args")).expect("json");
    assert_eq!(args["files"]["file"][0], "clip.wav");
    assert_eq!(args["files"]["file"][1], STANDARD.encode(AUDIO_BYTES));
    assert_eq!(args["files"]["file"][2], "audio/wav");
    assert_eq!(args["body"]["model"], "whisper");
}

/// Streaming transcript events compile text and token usage; the multipart
/// body carries the flattened stream options.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn streams_transcript_events() {
    let payload = concat!(
        "data: {\"type\":\"transcript.text.delta\",\"delta\":\"Hello \"}\n\n",
        "data: {\"type\":\"transcript.text.segment\",\"id\":\"seg_0\",\"text\":\"Hello \"}\n\n",
        "data: {\"type\":\"transcript.text.delta\",\"delta\":\"world\"}\n\n",
        "data: {\"type\":\"transcript.text.done\",\"text\":\"Hello world\",",
        "\"usage\":{\"type\":\"tokens\",\"input_tokens\":96,\"output_tokens\":31,\"total_tokens\":127}}\n\n",
        "data: [DONE]\n\n"
    );
    let (target, captured) = capture_server(http_sse(payload)).await;
    let mut backend = backend(target, RequestFormat::AudioTranslations, true);
    let outcome = resolve(&mut backend, &request()).await;

    assert_eq!(outcome.info.status, RequestStatus::Completed);
    assert_eq!(outcome.response.text.as_deref(), Some("Hello world"));
    assert_eq!(
        outcome.response.input_metrics.unclassified_total_tokens,
        Some(96)
    );
    assert_eq!(outcome.response.output_metrics.text_tokens, Some(31));

    let (headers, body) = captured.lock().expect("lock").clone();
    assert!(headers.starts_with("POST /v1/audio/translations HTTP/1.1"));
    let body_text = String::from_utf8_lossy(&body);
    assert!(body_text.contains("name=\"stream\""), "{body_text}");
    assert!(
        body_text.contains("name=\"stream_include_usage\""),
        "{body_text}"
    );
    assert!(
        body_text.contains("name=\"stream_continuous_usage_stats\""),
        "{body_text}"
    );
}

/// A success response without a top-level `text` is unusable.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn missing_transcript_text_errors() {
    let (target, _captured) = capture_server(http_json(r#"{"usage":{}}"#)).await;
    let mut backend = backend(target, RequestFormat::AudioTranscriptions, false);
    let outcome = resolve(&mut backend, &request()).await;

    assert_eq!(outcome.info.status, RequestStatus::Errored);
    assert!(outcome
        .info
        .error
        .as_deref()
        .unwrap_or("")
        .contains("UNUSABLE_BACKEND_RESPONSE"));
}

/// An empty transcript is valid.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn empty_transcript_is_valid() {
    let (target, _captured) = capture_server(http_json(r#"{"text":""}"#)).await;
    let mut backend = backend(target, RequestFormat::AudioTranslations, false);
    let outcome = resolve(&mut backend, &request()).await;

    assert_eq!(outcome.info.status, RequestStatus::Completed);
    assert_eq!(outcome.response.text.as_deref(), Some(""));
    assert_eq!(outcome.response.output_metrics.text_words, Some(0));
    assert_eq!(outcome.response.output_metrics.text_characters, Some(0));
}
