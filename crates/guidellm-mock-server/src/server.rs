//! HTTP/1.1 accept loop. Generation requests pass a fail-after counter and an
//! optional concurrency semaphore; the permit stays alive until the body drops.

use std::convert::Infallible;
use std::net::{SocketAddr, ToSocketAddrs};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use bytes::Bytes;
use futures::stream;
use guidellm_audio::encode_pcm16_wav;
use http_body::Body;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::{TcpListener, TcpSocket};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::{debug, info};

use crate::body::{self, error_body, FrameSet, Pool, Templates};
use crate::config::MockServerConfig;
use crate::scan::{self, usage_stats, Scan};
use crate::timing::{self, completion_tokens, DelayMode};
use crate::MockError;

type RespBody = http_body_util::combinators::BoxBody<Bytes, Infallible>;

/// Client-controlled speech parameters are clamped so one request cannot
/// request a multi-gigabyte buffer.
const MIN_SAMPLE_RATE: u32 = 8_000;
const MAX_SAMPLE_RATE: u32 = 192_000;
/// Upper bound on simulated output tokens; protects zero-delay buffers and
/// paced streams from a huge or saturated `max_tokens` value.
pub(crate) const MAX_SIMULATED_TOKENS: u64 = 100_000;

/// Clamp a requested output-token count to the mock server's hard ceiling.
fn simulated_tokens(tokens: u64) -> u64 {
    tokens.min(MAX_SIMULATED_TOKENS)
}

/// Shared, immutable-after-startup server state cloned (via `Arc`) into every
/// connection task.
struct State {
    config: MockServerConfig,
    templates: Templates,
    pool: Pool,
    delay: DelayMode,
    accepted: AtomicU64,
    semaphore: Option<Arc<Semaphore>>,
    processor: Option<Arc<guidellm_tokenizer::HfTokenizer>>,
}

/// Bind to `config.host:config.port` and run the accept loop until the
/// process is terminated.
pub async fn serve(config: MockServerConfig) -> Result<(), MockError> {
    config.validate()?;
    let addr = resolve(&config)?;
    let listener = bind(addr, config.reuseport)?;
    serve_listener(config, listener).await
}

/// Same as [`serve`] but takes an already-bound [`TcpListener`] (used by
/// tests and by `--reuseport` worker processes that share a pre-bound socket).
pub async fn serve_listener(
    config: MockServerConfig,
    listener: TcpListener,
) -> Result<(), MockError> {
    config.validate()?;
    raise_nofile_limit();
    let bound = listener.local_addr()?;
    debug!(
        request_latency = config.request_latency,
        request_latency_std = config.request_latency_std,
        "request-latency is accepted for CLI compatibility and is not applied"
    );
    let processor = match config.processor.as_deref().filter(|p| !p.is_empty()) {
        Some(model) => Some(Arc::new(
            guidellm_tokenizer::HfTokenizer::from_pretrained(model).await?,
        )),
        None => None,
    };
    if processor.is_none() {
        tracing::warn!(
            "--processor was not specified; prompt token counts use the mock \
             word/space counter and will not match the model tokenizer"
        );
    }
    let state = Arc::new(State {
        delay: DelayMode::from_config(&config),
        templates: Templates::build(&config.model),
        semaphore: config
            .max_concurrent_requests
            .map(|limit| Arc::new(Semaphore::new(limit))),
        pool: Pool::new(),
        accepted: AtomicU64::new(0),
        config,
        processor,
    });
    info!(
        %bound,
        model = %state.config.model,
        "GuideLLM mock server listening"
    );

    loop {
        // A transient accept error must not stop the listener. Once the
        // process is out of file descriptors, exiting here makes every later
        // connect fail.
        let (stream, _) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(err) => {
                tracing::warn!(error = %err, "accept failed");
                tokio::time::sleep(Duration::from_millis(20)).await;
                continue;
            }
        };
        if let Err(err) = stream.set_nodelay(true) {
            debug!(error = %err, "failed to set TCP_NODELAY");
        }
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            let io = TokioIo::new(stream);
            let service = service_fn(move |request| {
                let state = Arc::clone(&state);
                async move { Ok::<_, Infallible>(state.handle(request).await) }
            });
            // The timer arms hyper's header read timeout so an idle keep-alive
            // socket is closed instead of sitting open until the process runs
            // out of file descriptors.
            if let Err(err) = http1::Builder::new()
                .timer(TokioTimer::default())
                .keep_alive(true)
                .serve_connection(io, service)
                .await
            {
                debug!(error = %err, "connection closed");
            }
        });
    }
}

/// Lift the process soft limit on open files up to the hard limit.
///
/// macOS often starts a process at 256, which this server hits once GuideLLM
/// holds many sockets. The hard limit is usually much higher and can be used
/// without extra privileges.
fn raise_nofile_limit() {
    #[cfg(unix)]
    // Safety: `lim` is a stack rlimit; these calls only change this process.
    unsafe {
        let mut lim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) != 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "could not read the open file limit"
            );
            return;
        }
        let want = if lim.rlim_max == libc::RLIM_INFINITY {
            1_048_576
        } else {
            lim.rlim_max
        };
        if lim.rlim_cur >= want {
            debug!(
                limit = lim.rlim_cur,
                "open file limit already at the ceiling"
            );
            return;
        }
        let previous = lim.rlim_cur;
        lim.rlim_cur = want;
        if libc::setrlimit(libc::RLIMIT_NOFILE, &lim) != 0 {
            // macOS rejects very large values even when the hard limit is unlimited.
            lim.rlim_cur = 10_240.min(want);
            if lim.rlim_cur <= previous || libc::setrlimit(libc::RLIMIT_NOFILE, &lim) != 0 {
                tracing::warn!(
                    error = %std::io::Error::last_os_error(),
                    previous,
                    "could not raise the open file limit"
                );
                return;
            }
        }
        info!(limit = lim.rlim_cur, "raised open file limit");
    }
}

/// Resolve `host:port` from config into a concrete [`SocketAddr`].
fn resolve(config: &MockServerConfig) -> Result<SocketAddr, MockError> {
    let raw = format!("{}:{}", config.host, config.port);
    raw.to_socket_addrs()
        .map_err(|err| MockError::Bind(err.to_string()))?
        .next()
        .ok_or_else(|| MockError::Bind(format!("could not resolve {raw}")))
}

/// Create, configure (`SO_REUSEADDR`/`SO_REUSEPORT`), bind, and listen on a
/// socket for `addr`.
fn bind(addr: SocketAddr, reuseport: bool) -> Result<TcpListener, MockError> {
    let socket = match addr {
        SocketAddr::V4(_) => TcpSocket::new_v4()?,
        SocketAddr::V6(_) => TcpSocket::new_v6()?,
    };
    socket.set_reuseaddr(true)?;
    if reuseport {
        #[cfg(unix)]
        socket.set_reuseport(true)?;
        #[cfg(not(unix))]
        {
            return Err(MockError::Bind(
                "SO_REUSEPORT is not available on this platform".into(),
            ));
        }
    }
    socket
        .bind(addr)
        .map_err(|err| MockError::Bind(format!("{addr}: {err}")))?;
    socket
        .listen(8192)
        .map_err(|err| MockError::Bind(err.to_string()))
}

// Handlers return `Response` as their error type so a failure can go straight
// back to the client; boxing each error would only complicate every call site.
#[allow(clippy::result_large_err)]
impl State {
    /// Top-level request router: CORS preflight, fail-after/concurrency gates,
    /// then dispatch by method+path to the matching endpoint handler.
    async fn handle(&self, request: Request<Incoming>) -> Response<RespBody> {
        if self.config.log_request_received {
            info!(method = %request.method(), path = %request.uri().path(), "request received");
        }
        let method = request.method().clone();
        let path = request.uri().path().to_string();
        if method == Method::OPTIONS {
            return empty(StatusCode::NO_CONTENT);
        }

        // Embeddings and pooling are benchmark workloads too, so they share
        // the fail-after and concurrency gates with generation endpoints.
        let generation = matches!(
            (method.as_str(), path.as_str()),
            (
                "POST",
                "/v1/chat/completions"
                    | "/v1/completions"
                    | "/v1/responses"
                    | "/v1/audio/speech"
                    | "/v1/embeddings"
                    | "/pooling"
            )
        );
        if generation && self.over_fail_limit() {
            return json(
                StatusCode::INTERNAL_SERVER_ERROR,
                full(self.templates.fail.clone()),
            );
        }
        let permit = if generation {
            match self.acquire().await {
                Ok(permit) => permit,
                Err(response) => return response,
            }
        } else {
            None
        };

        let response = match (method.as_str(), path.as_str()) {
            ("GET", "/health") => json(StatusCode::OK, full(self.templates.health.clone())),
            ("GET", "/v1/models") => json(StatusCode::OK, full(self.templates.models.clone())),
            ("POST", "/v1/audio/transcriptions" | "/v1/audio/translations") => {
                json(StatusCode::OK, full(self.templates.audio.clone()))
            }
            ("POST", "/v1/audio/speech") => self.audio_speech(request).await,
            ("POST", "/v1/chat/completions") => self.generate(request, FrameSet::Chat).await,
            ("POST", "/v1/completions") => self.generate(request, FrameSet::Completions).await,
            ("POST", "/v1/responses") => self.generate(request, FrameSet::Responses).await,
            ("POST", "/v1/embeddings") => self.embeddings(request).await,
            ("POST", "/pooling") => json(StatusCode::OK, full(body::pooling_body())),
            ("POST", "/tokenize") => self.tokenize(request).await,
            ("POST", "/detokenize") => self.detokenize(request).await,
            _ => json(
                StatusCode::NOT_FOUND,
                full(self.templates.not_found.clone()),
            ),
        };
        with_permit(response, permit)
    }

    /// `true` once this is the (limit+1)-th generation request or later, used
    /// to simulate a server that starts failing after N requests.
    fn over_fail_limit(&self) -> bool {
        let Some(limit) = self.config.fail_after_requests else {
            return false;
        };
        let prev = self.accepted.fetch_add(1, Ordering::Relaxed);
        prev >= limit
    }

    async fn acquire(&self) -> Result<Option<OwnedSemaphorePermit>, Response<RespBody>> {
        let Some(semaphore) = &self.semaphore else {
            return Ok(None);
        };
        match Arc::clone(semaphore).acquire_owned().await {
            Ok(permit) => Ok(Some(permit)),
            Err(_) => Err(json(
                StatusCode::INTERNAL_SERVER_ERROR,
                full(self.templates.fail.clone()),
            )),
        }
    }

    async fn read_body(&self, request: Request<Incoming>) -> Result<Bytes, Response<RespBody>> {
        match request.into_body().collect().await {
            Ok(collected) => Ok(collected.to_bytes()),
            Err(_) => Err(json(
                StatusCode::BAD_REQUEST,
                full(error_body("Invalid request body")),
            )),
        }
    }

    /// Read the request body and run the fast [`scan::scan`] over it,
    /// capturing prompt text only when a real tokenizer needs it.
    async fn scanned(&self, request: Request<Incoming>) -> Result<Scan, Response<RespBody>> {
        let bytes = self.read_body(request).await?;
        let capture = self.processor.is_some();
        match scan::scan(&bytes, capture) {
            Ok(scan) => Ok(scan),
            Err(_) => Err(json(
                StatusCode::BAD_REQUEST,
                full(error_body("Invalid JSON in request body")),
            )),
        }
    }

    /// Prompt token count: the fast word-count scan result, or a real
    /// tokenizer encode (run on a blocking thread) when `--processor` is set.
    async fn text_tokens(&self, scan: &Scan) -> Result<u64, Response<RespBody>> {
        let Some(tokenizer) = &self.processor else {
            return Ok(scan.text_tokens);
        };
        let text = scan.prompt_text.clone().unwrap_or_default();
        let tokenizer = Arc::clone(tokenizer);
        match tokio::task::spawn_blocking(move || tokenizer.encode_len(&text)).await {
            Ok(Ok(len)) => Ok(len as u64),
            Ok(Err(err)) => Err(json(
                StatusCode::BAD_REQUEST,
                full(error_body(&err.to_string())),
            )),
            Err(_) => Err(json(
                StatusCode::INTERNAL_SERVER_ERROR,
                full(self.templates.fail.clone()),
            )),
        }
    }

    /// Shared handler for `/v1/chat/completions`, `/v1/completions`, and
    /// `/v1/responses`: scans the request to work out how many output tokens
    /// to simulate and whether a tool call was requested, then builds the
    /// response/stream.
    async fn generate(&self, request: Request<Incoming>, frames: FrameSet) -> Response<RespBody> {
        let scan = match self.scanned(request).await {
            Ok(scan) => scan,
            Err(response) => return response,
        };
        let text_tokens = match self.text_tokens(&scan).await {
            Ok(tokens) => tokens,
            Err(response) => return response,
        };
        let usage = usage_stats(&scan, text_tokens, &self.config);
        let cap = match frames {
            FrameSet::Chat => scan.chat_cap(),
            FrameSet::Completions => scan.max_tokens,
            FrameSet::Responses => scan.responses_cap(),
        };
        let tokens = if scan.tool_choice_required {
            1
        } else if scan.fixed_output() {
            // Synthetic workloads set `ignore_eos` to request an exact length.
            cap.unwrap_or_else(|| completion_tokens(&self.config, None))
        } else if matches!(frames, FrameSet::Completions) && scan.stop_is_null {
            cap.unwrap_or(0)
        } else {
            completion_tokens(&self.config, cap)
        };
        let tokens = simulated_tokens(tokens);
        if scan.modalities_audio && !scan.tool_choice_required {
            return self
                .finish_audio_chat(scan.stream, !scan.modalities_text, &scan)
                .await;
        }
        // Responses usage rides on response.completed even when the client omits
        // stream_options. Chat and completions follow include_usage.
        let include_usage = scan.include_usage || matches!(frames, FrameSet::Responses);
        let tool_name = scan
            .tool_choice_required
            .then(|| scan.tool_name.as_deref().unwrap_or("mock"));
        self.finish_generate(
            frames,
            tokens,
            &usage,
            scan.stream,
            tool_name,
            include_usage,
        )
        .await
    }

    async fn finish_generate(
        &self,
        frames: FrameSet,
        tokens: u64,
        usage: &scan::UsageStats,
        stream: bool,
        tool_name: Option<&str>,
        include_usage: bool,
    ) -> Response<RespBody> {
        if !stream {
            let delay = timing::nonstream_delay(&self.config, self.delay, tokens);
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            return json(
                StatusCode::OK,
                full(body::nonstream_body(
                    &self.pool,
                    &self.templates,
                    frames,
                    tokens,
                    usage,
                    tool_name.is_some(),
                    tool_name.unwrap_or("mock"),
                )),
            );
        }
        if let Some(tool_name) = tool_name {
            return self.tool_stream(frames, usage, tool_name);
        }
        match self.delay {
            DelayMode::Zero => sse(full(body::zero_delay_stream(
                &self.pool,
                &self.templates,
                frames,
                tokens,
                include_usage,
                usage,
            ))),
            DelayMode::Fixed { .. } | DelayMode::Jitter => {
                sse(self.paced_stream(frames, tokens, usage, include_usage))
            }
        }
    }

    /// `/v1/audio/speech`: raw WAV/PCM, raw streaming, or SSE.
    ///
    /// Four response shapes share one request parse: non-streaming body,
    /// `stream_format=audio` single body, SSE `speech.audio.delta` events, and
    /// the streamed variant. Sample rate is clamped and encoding failures are
    /// returned as 500s rather than silently emitting empty audio.
    async fn audio_speech(&self, request: Request<Incoming>) -> Response<RespBody> {
        let body = match self.read_body(request).await {
            Ok(body) => body,
            Err(response) => return response,
        };
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&body) else {
            return json(
                StatusCode::BAD_REQUEST,
                full(error_body("Invalid JSON in request body")),
            );
        };
        let Some(body) = value.as_object() else {
            return json(
                StatusCode::BAD_REQUEST,
                full(error_body("Expected a JSON object")),
            );
        };
        let response_format = body
            .get("response_format")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("wav");
        if !matches!(response_format, "wav" | "pcm") {
            return json(
                StatusCode::BAD_REQUEST,
                full(error_body("Mock speech supports wav and pcm")),
            );
        }
        let sample_rate = body
            .get("sample_rate")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(16_000);
        let Ok(sample_rate) = u32::try_from(sample_rate) else {
            return json(
                StatusCode::BAD_REQUEST,
                full(error_body("sample_rate must be a positive integer")),
            );
        };
        if sample_rate == 0 {
            return json(
                StatusCode::BAD_REQUEST,
                full(error_body("sample_rate must be a positive integer")),
            );
        }
        let sample_rate = sample_rate.clamp(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE);
        let stream_format = body
            .get("stream_format")
            .and_then(serde_json::Value::as_str);
        let stream = body
            .get("stream")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let streaming = matches!(stream_format, Some("audio" | "sse")) || stream;

        let pcm = mock_pcm(sample_rate, 0.4);
        let Ok(wav) = encode_pcm16_wav(&pcm, sample_rate, 1) else {
            return json(
                StatusCode::INTERNAL_SERVER_ERROR,
                full(error_body("failed to encode mock speech")),
            );
        };
        let mime = if response_format == "wav" {
            "audio/wav"
        } else {
            "audio/pcm"
        };

        if !streaming {
            return with_speech_headers(
                respond(
                    StatusCode::OK,
                    mime,
                    full(Bytes::from(if response_format == "wav" {
                        wav
                    } else {
                        pcm
                    })),
                ),
                sample_rate,
            );
        }

        if stream_format == Some("audio") {
            let mut data = if response_format == "wav" {
                wav.clone()
            } else {
                pcm.clone()
            };
            if response_format == "wav" {
                // `wav` already contains the header and all PCM.
                data = wav;
            }
            return with_speech_headers(
                respond(StatusCode::OK, mime, full(Bytes::from(data))),
                sample_rate,
            );
        }

        let half = pcm.len() / 2;
        let mut packets = vec![pcm[..half].to_vec(), pcm[half..].to_vec()];
        if response_format == "wav" {
            let header = wav
                .get(..wav.len().saturating_sub(pcm.len()))
                .unwrap_or(&[])
                .to_vec();
            if let Some(first) = packets.first_mut() {
                let mut with_header = header;
                with_header.extend_from_slice(first);
                *first = with_header;
            }
        }
        let mut events = String::new();
        for packet in &packets {
            let payload = packet.clone();
            let event = serde_json::json!({
                "type": "speech.audio.delta",
                "audio": STANDARD.encode(payload),
                "response_format": response_format,
                "sample_rate": sample_rate,
                "channels": 1,
            });
            events.push_str(&format!("event: speech.audio.delta\ndata: {event}\n\n"));
        }
        let done = serde_json::json!({
            "type": "speech.audio.done",
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_token_details": {"text_tokens": 0, "audio_tokens": 0},
            },
        });
        events.push_str(&format!("event: speech.audio.done\ndata: {done}\n\n"));
        sse(full(Bytes::from(events)))
    }

    /// Chat-completions audio output for `modalities` containing `"audio"`.
    async fn finish_audio_chat(
        &self,
        stream: bool,
        audio_only: bool,
        scan: &crate::scan::Scan,
    ) -> Response<RespBody> {
        let sample_rate = 32_000u32;
        let pcm = mock_pcm(sample_rate, 0.4);
        let Ok(wav) = encode_pcm16_wav(&pcm, sample_rate, 1) else {
            return json(
                StatusCode::INTERNAL_SERVER_ERROR,
                full(error_body("failed to encode mock chat audio")),
            );
        };
        let completion_tokens = if audio_only { 0 } else { 2 };
        let prompt_tokens = scan.text_tokens;
        let usage = serde_json::json!({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        });
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0);

        if !stream {
            let payload = serde_json::json!({
                "id": "chatcmpl-mock-audio",
                "object": "chat.completion",
                "created": created,
                "model": self.config.model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": if audio_only { serde_json::Value::Null } else { serde_json::json!("mock") },
                        "audio": {
                            "id": "audio-mock",
                            "data": STANDARD.encode(&wav),
                            "transcript": "",
                        },
                    },
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": sample_rate,
                        "frame_count": pcm.len() / 2,
                        "channels": 1,
                    },
                    "finish_reason": "stop",
                }],
                "usage": usage,
            });
            return json(StatusCode::OK, full(Bytes::from(payload.to_string())));
        }

        let half = pcm.len() / 2;
        let halves = [&pcm[..half], &pcm[half..]];
        let mut chunks = String::new();
        if !audio_only {
            let text = serde_json::json!({
                "id": "chatcmpl-mock-audio",
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.config.model,
                "choices": [{"index": 0, "delta": {"content": "mock"}, "finish_reason": null}],
            });
            chunks.push_str(&format!("data: {text}\n\n"));
        }
        for packet in halves {
            let Ok(packet_wav) = encode_pcm16_wav(packet, sample_rate, 1) else {
                return json(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    full(error_body("failed to encode mock chat audio")),
                );
            };
            let chunk = serde_json::json!({
                "id": "chatcmpl-mock-audio",
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.config.model,
                "modality": "audio",
                "choices": [{
                    "index": 0,
                    "delta": {"content": STANDARD.encode(packet_wav)},
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": sample_rate,
                        "frame_count": packet.len() / 2,
                        "channels": 1,
                    },
                    "finish_reason": null,
                }],
            });
            chunks.push_str(&format!("data: {chunk}\n\n"));
        }
        let finish = serde_json::json!({
            "id": "chatcmpl-mock-audio",
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.config.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        });
        chunks.push_str(&format!("data: {finish}\n\n"));
        let usage_chunk = serde_json::json!({
            "id": "chatcmpl-mock-audio",
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.config.model,
            "choices": [],
            "usage": usage,
        });
        chunks.push_str(&format!("data: {usage_chunk}\n\n"));
        chunks.push_str("data: [DONE]\n\n");
        sse(full(Bytes::from(chunks)))
    }

    /// One static tool-call frame, then the same finish/usage tail as an empty
    /// generation so the client still sees usage.
    fn tool_stream(
        &self,
        frames: FrameSet,
        usage: &scan::UsageStats,
        tool_name: &str,
    ) -> Response<RespBody> {
        let mut buf = Vec::new();
        match frames {
            FrameSet::Chat => {
                let name = body::escape_json(tool_name);
                let chunk = format!(
                    "data: {{\"id\":\"chatcmpl-mock\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"call_mock\",\"type\":\"function\",\"function\":{{\"name\":\"{name}\",\"arguments\":\"{{}}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                    self.templates.model_json
                );
                buf.extend_from_slice(chunk.as_bytes());
            }
            FrameSet::Responses => {
                let name = body::escape_json(tool_name);
                let chunk = format!(
                    "data: {{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{{\"type\":\"function_call\",\"call_id\":\"call_mock\",\"name\":\"{name}\",\"arguments\":\"\"}}}}\n\n"
                );
                buf.extend_from_slice(chunk.as_bytes());
            }
            FrameSet::Completions => {}
        }
        let tail = body::stream_tail(&self.pool, &self.templates, frames, 1, true, usage);
        buf.extend_from_slice(&tail);
        sse(full(Bytes::from(buf)))
    }

    /// Stream one frame per simulated token with TTFT/ITL pacing, followed by
    /// the finish/usage tail. `tokens` is already clamped by the caller.
    fn paced_stream(
        &self,
        frames: FrameSet,
        tokens: u64,
        usage: &scan::UsageStats,
        include_usage: bool,
    ) -> RespBody {
        let chunk = frames.chunk_owned(&self.templates);
        let tail = body::stream_tail(
            &self.pool,
            &self.templates,
            frames,
            tokens,
            include_usage,
            usage,
        );
        let mode = self.delay;
        let ttft_ms = self.config.ttft_ms;
        let ttft_std = self.config.ttft_ms_std;
        let itl_ms = self.config.itl_ms;
        let itl_std = self.config.itl_ms_std;
        let stream = stream::unfold(Paced::Start, move |step| {
            let chunk = chunk.clone();
            let tail = tail.clone();
            async move {
                match step {
                    Paced::Start => {
                        sleep_if(delay_for(mode, true, ttft_ms, ttft_std, itl_ms, itl_std)).await;
                        if tokens == 0 {
                            Some((Ok(Frame::data(tail)), Paced::End))
                        } else {
                            Some((Ok(Frame::data(chunk)), Paced::Token { index: 1 }))
                        }
                    }
                    Paced::Token { index } if index < tokens => {
                        sleep_if(delay_for(mode, false, ttft_ms, ttft_std, itl_ms, itl_std)).await;
                        Some((Ok(Frame::data(chunk)), Paced::Token { index: index + 1 }))
                    }
                    Paced::Token { .. } => Some((Ok(Frame::data(tail)), Paced::End)),
                    Paced::End => None,
                }
            }
        });
        StreamBody::new(stream).boxed()
    }

    async fn embeddings(&self, request: Request<Incoming>) -> Response<RespBody> {
        let scan = match self.scanned(request).await {
            Ok(scan) => scan,
            Err(response) => return response,
        };
        let text_tokens = match self.text_tokens(&scan).await {
            Ok(tokens) => tokens,
            Err(response) => return response,
        };
        let usage = usage_stats(&scan, text_tokens, &self.config);
        json(
            StatusCode::OK,
            full(body::embeddings_body(&self.pool, &usage)),
        )
    }

    async fn tokenize(&self, request: Request<Incoming>) -> Response<RespBody> {
        let scan = match self.scanned(request).await {
            Ok(scan) => scan,
            Err(response) => return response,
        };
        if let Some(tokenizer) = &self.processor {
            let text = scan.prompt_text.clone().unwrap_or_default();
            let tokenizer = Arc::clone(tokenizer);
            let ids = match tokio::task::spawn_blocking(move || tokenizer.encode_ids(&text)).await {
                Ok(Ok(ids)) => ids,
                Ok(Err(err)) => {
                    return json(StatusCode::BAD_REQUEST, full(error_body(&err.to_string())))
                }
                Err(_) => {
                    return json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        full(self.templates.fail.clone()),
                    )
                }
            };
            let count = ids.len() as u64;
            return json(
                StatusCode::OK,
                full(body::tokenize_body(&self.pool, count, Some(&ids))),
            );
        }
        json(
            StatusCode::OK,
            full(body::tokenize_body(&self.pool, scan.text_tokens, None)),
        )
    }

    async fn detokenize(&self, request: Request<Incoming>) -> Response<RespBody> {
        let scan = match self.scanned(request).await {
            Ok(scan) => scan,
            Err(response) => return response,
        };
        json(
            StatusCode::OK,
            full(body::detokenize_body(&self.pool, scan.detokenize_len)),
        )
    }
}

/// State machine for [`State::paced_stream`]'s `stream::unfold`: TTFT sleep
/// before the first token, then one ITL sleep per subsequent token.
enum Paced {
    Start,
    Token { index: u64 },
    End,
}

/// Sleep duration before the next SSE frame: TTFT if `first`, else ITL,
/// resolved per [`DelayMode`] (fixed vs. jittered).
fn delay_for(
    mode: DelayMode,
    first: bool,
    ttft_ms: f64,
    ttft_std: f64,
    itl_ms: f64,
    itl_std: f64,
) -> Duration {
    match mode {
        DelayMode::Zero => Duration::ZERO,
        DelayMode::Fixed { ttft, itl } => {
            if first {
                ttft
            } else {
                itl
            }
        }
        DelayMode::Jitter => {
            let (mean, std) = if first {
                (ttft_ms, ttft_std)
            } else {
                (itl_ms, itl_std)
            };
            Duration::from_secs_f64(timing::sample_number(mean, std).max(0.0) / 1000.0)
        }
    }
}

impl FrameSet {
    fn chunk_owned(&self, templates: &Templates) -> Bytes {
        match self {
            FrameSet::Chat => templates.chat_chunk.clone(),
            FrameSet::Completions => templates.completion_chunk.clone(),
            FrameSet::Responses => templates.response_delta.clone(),
        }
    }
}

async fn sleep_if(delay: Duration) {
    if !delay.is_zero() {
        tokio::time::sleep(delay).await;
    }
}

fn mock_pcm(sample_rate: u32, seconds: f64) -> Vec<u8> {
    // Defensive clamp: callers should already bound client-controlled rates.
    let sample_rate = sample_rate.clamp(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE);
    let frames = (sample_rate as f64 * seconds).round().max(1.0) as usize;
    vec![0u8; frames * 2]
}

fn with_speech_headers(mut response: Response<RespBody>, sample_rate: u32) -> Response<RespBody> {
    let headers = response.headers_mut();
    if let Ok(value) = hyper::header::HeaderValue::from_str(&sample_rate.to_string()) {
        headers.insert("X-Audio-Sample-Rate", value);
    }
    headers.insert(
        "X-Audio-Channels",
        hyper::header::HeaderValue::from_static("1"),
    );
    headers.insert(
        "x-vllm-omni-input-text-tokens",
        hyper::header::HeaderValue::from_static("0"),
    );
    headers.insert(
        "x-vllm-omni-input-audio-tokens",
        hyper::header::HeaderValue::from_static("0"),
    );
    headers.insert(
        "x-vllm-omni-output-tokens",
        hyper::header::HeaderValue::from_static("0"),
    );
    response
}

fn full(bytes: Bytes) -> RespBody {
    Full::new(bytes).boxed()
}

fn json(status: StatusCode, body: RespBody) -> Response<RespBody> {
    respond(status, "application/json", body)
}

fn sse(body: RespBody) -> Response<RespBody> {
    respond(status_ok_sse(), "text/event-stream", body)
}

fn status_ok_sse() -> StatusCode {
    StatusCode::OK
}

fn empty(status: StatusCode) -> Response<RespBody> {
    respond(status, "text/plain", full(Bytes::new()))
}

fn respond(status: StatusCode, content_type: &str, body: RespBody) -> Response<RespBody> {
    let mut builder = Response::builder()
        .status(status)
        .header(hyper::header::CONTENT_TYPE, content_type)
        .header(hyper::header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
        .header(
            hyper::header::ACCESS_CONTROL_ALLOW_METHODS,
            "GET, POST, OPTIONS",
        )
        .header(hyper::header::ACCESS_CONTROL_ALLOW_HEADERS, "*")
        .header(hyper::header::SERVER, "guidellm-mock-server");
    if content_type == "text/event-stream" {
        builder = builder
            .header(hyper::header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", "no");
    }
    builder.body(body).unwrap_or_else(|_| {
        Response::new(full(Bytes::from_static(
            b"{\"error\":{\"message\":\"response\"}}",
        )))
    })
}

/// Wraps a response body so a concurrency-limiting semaphore permit is held
/// (and released) for the full lifetime of the response body, not just the
/// handler call.
struct Guarded {
    inner: RespBody,
    _permit: Option<OwnedSemaphorePermit>,
}

impl Body for Guarded {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

/// Attach `permit` to the response via [`Guarded`] if one was acquired, so it
/// is released only once the body finishes streaming to the client.
fn with_permit(
    response: Response<RespBody>,
    permit: Option<OwnedSemaphorePermit>,
) -> Response<RespBody> {
    if permit.is_none() {
        return response;
    }
    let (parts, body) = response.into_parts();
    let guarded = Guarded {
        inner: body,
        _permit: permit,
    }
    .boxed();
    Response::from_parts(parts, guarded)
}

#[cfg(test)]
mod limit_tests {
    use super::*;

    /// Client-supplied sample rates and token counts are bounded.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn mock_output_is_bounded() {
        let bytes = mock_pcm(u32::MAX, 0.4);
        assert!(bytes.len() <= MAX_SAMPLE_RATE as usize * 2);
        assert!(!bytes.is_empty());
        assert_eq!(simulated_tokens(u64::MAX), MAX_SIMULATED_TOKENS);
        assert_eq!(simulated_tokens(5), 5);
    }
}
