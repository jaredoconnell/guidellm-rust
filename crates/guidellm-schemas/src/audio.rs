//! Audio payloads, output media, and the measured/derived metric split.

use std::collections::BTreeMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

/// Synthetic-audio formats accepted by the upstream `synthetic_audio` config.
///
/// `ogg` and `aac` parse for config compatibility, but this port has no
/// pure-Rust encoder for them and rejects synthesis at data-source creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    #[default]
    Wav,
    Mp3,
    Flac,
    Ogg,
    Aac,
}

impl AudioFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Mp3 => "mp3",
            Self::Flac => "flac",
            Self::Ogg => "ogg",
            Self::Aac => "aac",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Mp3 => "audio/mpeg",
            Self::Flac => "audio/flac",
            Self::Ogg => "audio/ogg",
            Self::Aac => "audio/aac",
        }
    }

    /// Whether this port can synthesize the format from PCM samples.
    pub fn synthesis_supported(self) -> bool {
        matches!(self, Self::Wav | Self::Mp3 | Self::Flac)
    }
}

/// Waveform content for `kind=synthetic_audio`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SyntheticAudioContent {
    #[default]
    Sine,
    Noise,
    Silence,
}

/// One encoded audio input attached to a request (synthetic or dataset column).
///
/// `payload_base64` is prefilled during dataset finalization so request
/// building never encodes on the request path.
#[derive(Debug, Clone, Default)]
pub struct AudioInput {
    pub data: Bytes,
    /// Lower-case wire format, e.g. `wav`, `pcm`, `mp3`.
    pub format: String,
    pub file_name: Option<String>,
    pub mimetype: Option<String>,
    pub audio_samples: Option<u64>,
    pub audio_seconds: Option<f64>,
    pub audio_bytes: Option<u64>,
    pub transcript: Option<String>,
    pub payload_base64: Option<String>,
}

impl AudioInput {
    pub fn new(data: Bytes, format: impl Into<String>) -> Self {
        let audio_bytes = Some(data.len() as u64);
        Self {
            data,
            format: format.into(),
            audio_bytes,
            ..Default::default()
        }
    }

    pub fn data_uri(&self) -> Option<String> {
        let payload = self.payload_base64.as_deref()?;
        let format = if self.format.is_empty() {
            "wav"
        } else {
            self.format.as_str()
        };
        Some(format!("data:audio/{format};base64,{payload}"))
    }
}

/// Per-packet generated media. Bytes are internal; reports carry metadata only
/// unless output retention explicitly encodes them.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OutputMedia {
    #[serde(default)]
    pub modality: String,
    #[serde(skip)]
    pub data: Bytes,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choice_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_samples: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_seconds: Option<f64>,
}

/// How a derived value was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MetricValueSource {
    /// Metadata supplied by the server (headers, SSE fields, `audio_metadata`).
    Server,
    /// Configured output layout hint (`audio_output_sample_rate`/channels).
    BackendHint,
    /// Parsed from the PCM/WAV payload layout.
    #[default]
    PayloadLayout,
    /// Obtained by decoding a compressed container.
    Decoder,
}

/// A derived value plus where it came from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sourced<T> {
    pub value: T,
    pub source: MetricValueSource,
}

impl<T> Sourced<T> {
    pub fn new(value: T, source: MetricValueSource) -> Self {
        Self { value, source }
    }
}

/// Post-computed audio measurements. Never merged into [`crate::UsageMetrics`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DerivedAudioMetrics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<Sourced<u64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<Sourced<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<Sourced<u64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttfp_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtf: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub underrun_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuity_ok: Option<bool>,
}

impl DerivedAudioMetrics {
    pub fn resolved_samples(&self) -> Option<u64> {
        self.samples.map(|value| value.value)
    }

    pub fn resolved_seconds(&self) -> Option<f64> {
        self.seconds.map(|value| value.value)
    }

    pub fn resolved_bytes(&self) -> Option<u64> {
        self.bytes.map(|value| value.value)
    }
}

/// Result of the post-request audio finalizer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FinalizedAudio {
    #[serde(default)]
    pub media: Vec<OutputMedia>,
    #[serde(default)]
    pub metrics: DerivedAudioMetrics,
    /// Generated media present with no text, reasoning, or tool calls.
    #[serde(default)]
    pub audio_only: bool,
    /// Transcript-only chat stream fallback (used when the response has no text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript_text: Option<String>,
}

/// Whether request-side output estimates may fill missing server output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutputMetricPolicy {
    /// Text and mixed text/audio: request output budgets may fill gaps.
    #[default]
    AllowRequestFallback,
    /// Speech and audio-only chat: only server-reported output is used.
    ServerOnly,
}

/// Provenance of a resolved input/output usage value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UsageSource {
    #[default]
    None,
    Server,
    RequestEstimate,
    Mixed,
}

/// Chat `choice.audio_metadata` (server-reported packet layout).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AudioMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate_hz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<u32>,
}

/// One raw byte chunk from a raw-byte streaming response.
#[derive(Debug, Clone)]
pub struct CapturedChunk {
    /// Seconds since `request_start`.
    pub arrival_s: f64,
    pub data: Bytes,
}

/// Chat `delta.audio` metadata (payload may be absent on metadata-only events).
#[derive(Debug, Clone, Default)]
pub struct CapturedChatAudio {
    pub id: Option<String>,
    pub transcript: Option<String>,
    pub expires_at: Option<f64>,
    /// Format carried by the `audio` object, when present.
    pub format: Option<String>,
}

/// Cheap per-event capture recorded while a response stream is read.
#[derive(Debug, Clone)]
pub enum CapturedEvent {
    SpeechDelta {
        arrival_s: f64,
        audio_base64: String,
        format: Option<String>,
        sample_rate: Option<u32>,
        channels: Option<u32>,
    },
    SpeechDone {
        usage: Option<serde_json::Value>,
        duration: Option<f64>,
    },
    SpeechError {
        message: String,
    },
    ChatAudio {
        arrival_s: f64,
        choice_index: u32,
        /// Base64 audio carried by `delta.content` (modality == "audio") or
        /// `delta.audio.data`.
        data_base64: Option<String>,
        audio: Option<CapturedChatAudio>,
        metadata: Option<AudioMetadata>,
        /// Set when `message.audio` was present but unusable.
        malformed: Option<String>,
    },
    ChatChoiceFinished,
    ChatDone,
}

#[derive(Debug, Clone)]
pub enum CaptureMode {
    /// Non-streaming: complete body plus lower-cased response headers.
    Body {
        data: Bytes,
        headers: BTreeMap<String, String>,
    },
    /// `stream_format=audio`: raw byte chunks in arrival order.
    Raw {
        chunks: Vec<CapturedChunk>,
        headers: BTreeMap<String, String>,
    },
    /// SSE events that carry audio or protocol state.
    Sse { events: Vec<CapturedEvent> },
}

/// Everything the deferred audio finalizer needs, captured on the hot path.
#[derive(Debug, Clone)]
pub struct AudioCapture {
    pub mode: CaptureMode,
    /// Backend `audio_output_sample_rate`.
    pub sample_rate_hint: Option<u32>,
    /// Backend `audio_output_channels`.
    pub channels_hint: Option<u32>,
    /// `response_format` from the final request body (defaults to `wav`).
    pub requested_format: String,
    /// `stream_format` from the final request body, when present.
    pub stream_format: Option<String>,
    /// Chat `modalities` contained `"audio"`.
    pub audio_requested: bool,
    /// Whether this response was streamed (enables TTFP/continuity).
    pub streaming: bool,
    /// True for `/v1/audio/speech`; false for chat/completions.
    pub speech: bool,
}
