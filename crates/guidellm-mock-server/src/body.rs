//! Prebuilt SSE and JSON bodies. The zero-delay path copies static frames into
//! one pooled buffer so a response is a single write.

use std::sync::Arc;

use std::io::Write;

use bytes::Bytes;
use parking_lot::Mutex;

use crate::scan::UsageStats;
use crate::server::MAX_SIMULATED_TOKENS;

const DONE: &[u8] = b"data: [DONE]\n\n";

/// Buffers larger than this are freed instead of pooled, so one large response
/// cannot pin memory in the idle pool forever.
const MAX_POOLED_BUFFER_BYTES: usize = 1 << 20;
/// Maximum number of idle buffers retained.
const MAX_POOLED_BUFFERS: usize = 8;

/// Pre-rendered byte fragments shared by every response of a given model, so
/// per-request bodies are assembled by copying/repeating these rather than
/// re-serializing JSON each time.
pub(crate) struct Templates {
    pub chat_chunk: Bytes,
    pub chat_finish: Bytes,
    pub chat_usage_prefix: Bytes,
    pub completion_chunk: Bytes,
    pub completion_finish: Bytes,
    pub completion_usage_prefix: Bytes,
    pub response_delta: Bytes,
    pub done: Bytes,
    pub model_json: String,
    pub health: Bytes,
    pub models: Bytes,
    pub audio: Bytes,
    pub not_found: Bytes,
    pub fail: Bytes,
}

impl Templates {
    pub(crate) fn build(model: &str) -> Self {
        let model_json = escape_json(model);
        let chat_chunk = format!(
            "data: {{\"id\":\"chatcmpl-mock\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"{model_json}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"x\"}},\"finish_reason\":null}}]}}\n\n"
        );
        let chat_finish = format!(
            "data: {{\"id\":\"chatcmpl-mock\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"{model_json}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n"
        );
        let chat_usage_prefix = format!(
            "data: {{\"id\":\"chatcmpl-mock\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"{model_json}\",\"choices\":[],\"usage\":"
        );
        // arguments "{}" is written as "{{}}" so format! emits a JSON object.
        let completion_chunk = format!(
            "data: {{\"id\":\"cmpl-mock\",\"object\":\"text_completion\",\"created\":0,\"model\":\"{model_json}\",\"choices\":[{{\"text\":\"x\",\"index\":0,\"finish_reason\":null}}]}}\n\n"
        );
        let completion_finish = format!(
            "data: {{\"id\":\"cmpl-mock\",\"object\":\"text_completion\",\"created\":0,\"model\":\"{model_json}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":\"stop\"}}]}}\n\n"
        );
        let completion_usage_prefix = format!(
            "data: {{\"id\":\"cmpl-mock\",\"object\":\"text_completion\",\"created\":0,\"model\":\"{model_json}\",\"choices\":[],\"usage\":"
        );
        let response_delta =
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n\n".to_string();
        let models = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{model_json}\",\"object\":\"model\",\"owned_by\":\"guidellm-mock\"}}]}}"
        );
        Self {
            chat_chunk: Bytes::from(chat_chunk),
            chat_finish: Bytes::from(chat_finish),
            chat_usage_prefix: Bytes::from(chat_usage_prefix),
            completion_chunk: Bytes::from(completion_chunk),
            completion_finish: Bytes::from(completion_finish),
            completion_usage_prefix: Bytes::from(completion_usage_prefix),
            response_delta: Bytes::from(response_delta),
            done: Bytes::from_static(DONE),
            model_json,
            health: Bytes::from_static(b"{\"status\":\"healthy\",\"timestamp\":0}"),
            models: Bytes::from(models),
            audio: Bytes::from_static(
                b"{\"text\":\"mock\",\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2,\"seconds\":0}}",
            ),
            not_found: Bytes::from_static(
                b"{\"error\":{\"message\":\"Not Found\",\"type\":\"not_found_error\",\"code\":\"not_found\"}}",
            ),
            fail: Bytes::from_static(
                b"{\"error\":{\"message\":\"Mock server failing after configured request limit\",\"type\":\"server_error\",\"code\":\"internal_error\"}}",
            ),
        }
    }
}

/// Write formatted bytes directly into a reused `Vec<u8>` buffer, avoiding an
/// intermediate `String` allocation on the hot response-body path.
fn put(buf: &mut Vec<u8>, args: std::fmt::Arguments<'_>) {
    buf.write_fmt(args).expect("format into vec");
}

pub(crate) fn escape_json(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => {
                let _ = std::fmt::Write::write_fmt(&mut out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Buffer pool for building response bodies without allocating a fresh
/// `Vec<u8>` per request; buffers are returned to the pool via [`Recycle`]'s
/// `Drop` impl once the response is sent.
#[derive(Clone)]
pub(crate) struct Pool {
    inner: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl Pool {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Take a cleared buffer from the pool, or allocate a new one if empty.
    fn take(&self) -> Vec<u8> {
        self.inner.lock().pop().unwrap_or_default()
    }

    fn recycle(&self, mut buf: Vec<u8>) {
        buf.clear();
        if buf.capacity() > MAX_POOLED_BUFFER_BYTES {
            return;
        }
        let mut pool = self.inner.lock();
        if pool.len() < MAX_POOLED_BUFFERS {
            pool.push(buf);
        }
    }

    /// Freeze a built buffer into [`Bytes`] that recycles itself back to this
    /// pool when dropped (see [`Recycle`]).
    pub(crate) fn freeze(&self, buf: Vec<u8>) -> Bytes {
        Bytes::from_owner(Recycle {
            buf,
            pool: self.clone(),
        })
    }
}

/// [`Bytes`] backing storage that returns its buffer to the owning [`Pool`]
/// on drop (via `Bytes::from_owner`), instead of deallocating it.
struct Recycle {
    buf: Vec<u8>,
    pool: Pool,
}

impl AsRef<[u8]> for Recycle {
    fn as_ref(&self) -> &[u8] {
        &self.buf
    }
}

impl Drop for Recycle {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        self.pool.recycle(buf);
    }
}

/// Which streaming endpoint shape to render (each uses a different SSE event
/// schema), selecting the right template fragments from [`Templates`].
pub(crate) enum FrameSet {
    Chat,
    Completions,
    Responses,
}

impl FrameSet {
    fn chunk<'a>(&self, templates: &'a Templates) -> &'a Bytes {
        match self {
            FrameSet::Chat => &templates.chat_chunk,
            FrameSet::Completions => &templates.completion_chunk,
            FrameSet::Responses => &templates.response_delta,
        }
    }

    fn finish<'a>(&self, templates: &'a Templates) -> Option<&'a Bytes> {
        match self {
            FrameSet::Chat => Some(&templates.chat_finish),
            FrameSet::Completions => Some(&templates.completion_finish),
            FrameSet::Responses => None,
        }
    }
}

/// Finish, optional usage, and `[DONE]` without content frames (paced streams).
pub(crate) fn stream_tail(
    pool: &Pool,
    templates: &Templates,
    frames: FrameSet,
    completion_tokens: u64,
    include_usage: bool,
    usage: &UsageStats,
) -> Bytes {
    let mut buf = pool.take();
    buf.reserve(1024);
    if let Some(finish) = frames.finish(templates) {
        buf.extend_from_slice(finish);
    }
    if include_usage {
        append_stream_usage(&mut buf, templates, &frames, usage, completion_tokens);
    } else if matches!(frames, FrameSet::Responses) {
        append_response_completed(&mut buf, usage, completion_tokens);
    }
    if !matches!(frames, FrameSet::Responses) {
        buf.extend_from_slice(&templates.done);
    }
    pool.freeze(buf)
}

/// One contiguous SSE body: content frames, finish, optional usage, `[DONE]`.
pub(crate) fn zero_delay_stream(
    pool: &Pool,
    templates: &Templates,
    frames: FrameSet,
    tokens: u64,
    include_usage: bool,
    usage: &UsageStats,
) -> Bytes {
    let chunk = frames.chunk(templates);
    let mut buf = pool.take();
    // Defensive cap: the handler already clamps, but this is the allocation
    // site that would otherwise panic on a saturated token count.
    let tokens_us = tokens.min(MAX_SIMULATED_TOKENS).min(usize::MAX as u64) as usize;
    buf.reserve(chunk.len().saturating_mul(tokens_us).saturating_add(1024));
    for _ in 0..tokens_us {
        buf.extend_from_slice(chunk);
    }
    if let Some(finish) = frames.finish(templates) {
        buf.extend_from_slice(finish);
    }
    if include_usage {
        append_stream_usage(&mut buf, templates, &frames, usage, tokens);
    } else if matches!(frames, FrameSet::Responses) {
        append_response_completed(&mut buf, usage, tokens);
    }
    if !matches!(frames, FrameSet::Responses) {
        buf.extend_from_slice(&templates.done);
    }
    pool.freeze(buf)
}

fn append_stream_usage(
    buf: &mut Vec<u8>,
    templates: &Templates,
    frames: &FrameSet,
    usage: &UsageStats,
    completion: u64,
) {
    match frames {
        FrameSet::Chat => {
            buf.extend_from_slice(&templates.chat_usage_prefix);
            append_chat_usage(buf, usage, completion);
            buf.extend_from_slice(b"}\n\n");
        }
        FrameSet::Completions => {
            buf.extend_from_slice(&templates.completion_usage_prefix);
            append_chat_usage(buf, usage, completion);
            buf.extend_from_slice(b"}\n\n");
        }
        FrameSet::Responses => append_response_completed(buf, usage, completion),
    }
}

fn append_response_completed(buf: &mut Vec<u8>, usage: &UsageStats, completion: u64) {
    let total = usage.prompt_tokens + completion;
    put(
        buf,
        format_args!(
            "data: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_mock\",\"status\":\"completed\",\"usage\":{{\"input_tokens\":{},\"output_tokens\":{},\"total_tokens\":{}}}}}}}\n\n",
            usage.prompt_tokens, completion, total
        ),
    );
}

fn append_chat_usage(buf: &mut Vec<u8>, usage: &UsageStats, completion: u64) {
    let total = usage.prompt_tokens + completion;
    put(
        buf,
        format_args!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}",
            usage.prompt_tokens, completion, total
        ),
    );
    if usage.image_tokens.is_some() || usage.video_tokens.is_some() || usage.audio_tokens.is_some()
    {
        put(
            buf,
            format_args!(
                ",\"prompt_tokens_details\":{{\"prompt_tokens\":{}",
                usage.text_tokens
            ),
        );
        if let Some(image) = usage.image_tokens {
            put(buf, format_args!(",\"image_tokens\":{image}"));
        }
        if let Some(video) = usage.video_tokens {
            put(buf, format_args!(",\"video_tokens\":{video}"));
        }
        if let Some(audio) = usage.audio_tokens {
            put(buf, format_args!(",\"audio_tokens\":{audio}"));
        }
        if let Some(seconds) = usage.audio_seconds {
            put(buf, format_args!(",\"seconds\":{seconds:.3}"));
        }
        buf.push(b'}');
    }
    buf.push(b'}');
}

/// Build a complete non-streaming JSON response body (chat/completions/responses,
/// optionally a mocked tool call instead of text content).
pub(crate) fn nonstream_body(
    pool: &Pool,
    templates: &Templates,
    frames: FrameSet,
    tokens: u64,
    usage: &UsageStats,
    tool: bool,
    tool_name: &str,
) -> Bytes {
    let mut buf = pool.take();
    let n = tokens.min(usize::MAX as u64) as usize;
    match frames {
        FrameSet::Chat if tool => {
            let name = escape_json(tool_name);
            put(
                &mut buf,
                format_args!(
                    "{{\"id\":\"chatcmpl-mock\",\"object\":\"chat.completion\",\"created\":0,\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{{\"id\":\"call_mock\",\"type\":\"function\",\"function\":{{\"name\":\"{name}\",\"arguments\":\"{{}}\"}}}}]}},\"finish_reason\":\"tool_calls\"}}],\"usage\":",
                    templates.model_json
                ),
            );
            append_chat_usage(&mut buf, usage, 1);
            buf.push(b'}');
        }
        FrameSet::Chat => {
            put(
                &mut buf,
                format_args!(
                    "{{\"id\":\"chatcmpl-mock\",\"object\":\"chat.completion\",\"created\":0,\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"",
                    templates.model_json
                ),
            );
            buf.extend(std::iter::repeat_n(b'x', n));
            buf.extend_from_slice(b"\"},\"finish_reason\":\"stop\"}],\"usage\":");
            append_chat_usage(&mut buf, usage, tokens);
            buf.push(b'}');
        }
        FrameSet::Completions => {
            put(
                &mut buf,
                format_args!(
                    "{{\"id\":\"cmpl-mock\",\"object\":\"text_completion\",\"created\":0,\"model\":\"{}\",\"choices\":[{{\"text\":\"",
                    templates.model_json
                ),
            );
            buf.extend(std::iter::repeat_n(b'x', n));
            buf.extend_from_slice(b"\",\"index\":0,\"finish_reason\":\"stop\"}],\"usage\":");
            append_chat_usage(&mut buf, usage, tokens);
            buf.push(b'}');
        }
        FrameSet::Responses if tool => {
            let name = escape_json(tool_name);
            put(
                &mut buf,
                format_args!(
                    "{{\"id\":\"resp_mock\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{{\"type\":\"function_call\",\"call_id\":\"call_mock\",\"name\":\"{name}\",\"arguments\":\"{{}}\"}}],\"usage\":"
                ),
            );
            append_response_usage(&mut buf, usage, 1);
            buf.push(b'}');
        }
        FrameSet::Responses => {
            put(
                &mut buf,
                format_args!(
                    "{{\"id\":\"resp_mock\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"{}\",\"output\":[{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"",
                    templates.model_json
                ),
            );
            buf.extend(std::iter::repeat_n(b'x', n));
            buf.extend_from_slice(b"\"}]}],\"usage\":");
            append_response_usage(&mut buf, usage, tokens);
            buf.push(b'}');
        }
    }
    pool.freeze(buf)
}

fn append_response_usage(buf: &mut Vec<u8>, usage: &UsageStats, completion: u64) {
    let total = usage.prompt_tokens + completion;
    put(
        buf,
        format_args!(
            "{{\"input_tokens\":{},\"output_tokens\":{},\"total_tokens\":{}}}",
            usage.prompt_tokens, completion, total
        ),
    );
}

/// `/tokenize` response: either echo real `ids` or fill with placeholder `1`s
/// when the mock has no real tokenizer for the request.
pub(crate) fn tokenize_body(pool: &Pool, count: u64, ids: Option<&[u32]>) -> Bytes {
    let mut buf = pool.take();
    put(&mut buf, format_args!("{{\"count\":{count},\"tokens\":["));
    if let Some(ids) = ids {
        for (i, id) in ids.iter().enumerate() {
            if i > 0 {
                buf.push(b',');
            }
            put(&mut buf, format_args!("{id}"));
        }
    } else {
        let n = count.min(usize::MAX as u64) as usize;
        for i in 0..n {
            if i > 0 {
                buf.push(b',');
            }
            buf.push(b'1');
        }
    }
    buf.extend_from_slice(b"]}");
    pool.freeze(buf)
}

pub(crate) fn detokenize_body(pool: &Pool, tokens: u64) -> Bytes {
    let mut buf = pool.take();
    buf.extend_from_slice(b"{\"text\":\"");
    buf.extend(std::iter::repeat_n(
        b'x',
        tokens.min(usize::MAX as u64) as usize,
    ));
    buf.extend_from_slice(b"\"}");
    pool.freeze(buf)
}

pub(crate) fn pooling_body() -> Bytes {
    Bytes::from_static(br#"{"id":"pool_mock","data":[0.0]}"#)
}

pub(crate) fn embeddings_body(pool: &Pool, usage: &UsageStats) -> Bytes {
    let mut buf = pool.take();
    put(
        &mut buf,
        format_args!(
            "{{\"object\":\"list\",\"data\":[{{\"object\":\"embedding\",\"index\":0,\"embedding\":[0.0]}}],\"usage\":{{\"prompt_tokens\":{},\"total_tokens\":{}}}}}",
            usage.prompt_tokens, usage.prompt_tokens
        ),
    );
    pool.freeze(buf)
}

pub(crate) fn error_body(message: &str) -> Bytes {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"{\"error\":{\"message\":\"");
    buf.extend_from_slice(escape_json(message).as_bytes());
    buf.extend_from_slice(b"\",\"type\":\"invalid_request_error\",\"code\":\"invalid_request\"}}");
    Bytes::from(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::UsageStats;

    fn stats() -> UsageStats {
        UsageStats {
            prompt_tokens: 1,
            text_tokens: 1,
            image_tokens: None,
            video_tokens: None,
            audio_tokens: None,
            audio_seconds: None,
        }
    }

    /// Oversized token counts and buffers cannot grow without bound.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn stream_and_pool_are_bounded() {
        let templates = Templates::build("m");
        let bytes = zero_delay_stream(
            &Pool::new(),
            &templates,
            FrameSet::Chat,
            u64::MAX,
            false,
            &stats(),
        );
        assert!(bytes.len() < 100_000_000);

        let pool = Pool::new();
        pool.recycle(vec![0u8; MAX_POOLED_BUFFER_BYTES + 1]);
        assert!(pool.inner.lock().is_empty());
        pool.recycle(vec![0u8; 16]);
        assert_eq!(pool.inner.lock().len(), 1);
    }

    /// Tool-call JSON stays valid after brace escaping in the format string.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn tool_call_json_parses() {
        let templates = Templates::build("m");
        let bytes = nonstream_body(
            &Pool::new(),
            &templates,
            FrameSet::Chat,
            1,
            &stats(),
            true,
            "mock",
        );
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("tool json");
        assert_eq!(value["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            value["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            "{}"
        );
    }
}
