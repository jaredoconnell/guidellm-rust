//! Deferred audio finalization: all codec/layout work for a completed response.

use std::collections::BTreeMap;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use guidellm_audio::{
    compute_audio_continuity, decode_with_metadata, pcm16_layout, AudioError, Pcm16Layout,
    DEFAULT_AUDIO_UNDERRUN_THRESHOLD_SEC, PCM16_BYTES_PER_SAMPLE,
};
use guidellm_schemas::{
    AudioCapture, AudioMetadata, CaptureMode, CapturedChunk, CapturedEvent, DerivedAudioMetrics,
    FinalizedAudio, MetricValueSource, OutputMedia, RequestTimings, Sourced,
};

struct Packet {
    media: OutputMedia,
    samples: Option<Sourced<u64>>,
    seconds: Option<Sourced<f64>>,
    bytes: u64,
    sample_rate: Option<u32>,
    channels: Option<u32>,
    arrival_s: Option<f64>,
}

struct PacketMetrics {
    samples: Option<Sourced<u64>>,
    seconds: Option<Sourced<f64>>,
    sample_rate: Option<u32>,
    channels: Option<u32>,
    layout: Option<Pcm16Layout>,
}

/// Finalize a captured audio response. Pure: returns derived data without
/// mutating measured usage.
pub fn finalize_audio(
    capture: AudioCapture,
    timings: &RequestTimings,
    expected_complete: bool,
    measured_seconds: Option<f64>,
) -> Result<FinalizedAudio, AudioError> {
    match &capture.mode {
        CaptureMode::Body { data, headers } => {
            finalize_body(&capture, data.clone(), headers, timings, measured_seconds)
        }
        CaptureMode::Raw { chunks, headers } => finalize_raw(
            &capture,
            chunks,
            headers,
            timings,
            expected_complete,
            measured_seconds,
        ),
        CaptureMode::Sse { events } => finalize_sse(
            &capture,
            events,
            timings,
            expected_complete,
            measured_seconds,
        ),
    }
}

fn finalize_body(
    capture: &AudioCapture,
    data: bytes::Bytes,
    headers: &BTreeMap<String, String>,
    timings: &RequestTimings,
    measured_seconds: Option<f64>,
) -> Result<FinalizedAudio, AudioError> {
    if data.is_empty() {
        return Err(AudioError::Unusable(
            "backend resolved with empty audio payload".into(),
        ));
    }
    let format = capture.requested_format.to_ascii_lowercase();
    let (rate, channels) = layout_hints(headers, capture);
    let metrics = packet_metrics(
        &data,
        &format,
        rate,
        channels,
        None,
        true,
        false,
        measured_seconds,
    )?;
    let media = OutputMedia {
        modality: "audio".into(),
        data,
        format: Some(format),
        ..Default::default()
    };
    let bytes = media.data.len() as u64;
    let seconds = metrics.seconds.map(|value| value.value);
    let rtf = derive_rtf(timings, None, seconds);
    Ok(FinalizedAudio {
        media: vec![media],
        metrics: DerivedAudioMetrics {
            samples: metrics.samples,
            seconds: metrics.seconds,
            bytes: Some(Sourced::new(bytes, MetricValueSource::PayloadLayout)),
            ttfp_ms: None,
            rtf,
            underrun_seconds: None,
            continuity_ok: None,
        },
        audio_only: false,
        transcript_text: None,
    })
}

fn finalize_raw(
    capture: &AudioCapture,
    chunks: &[CapturedChunk],
    headers: &BTreeMap<String, String>,
    timings: &RequestTimings,
    expected_complete: bool,
    measured_seconds: Option<f64>,
) -> Result<FinalizedAudio, AudioError> {
    if chunks.is_empty() {
        if capture.audio_requested && expected_complete {
            return Err(AudioError::Unusable(
                "backend resolved with empty audio payload".into(),
            ));
        }
        return Ok(FinalizedAudio::default());
    }
    let format = capture.requested_format.to_ascii_lowercase();
    let data: Vec<u8> = chunks
        .iter()
        .flat_map(|chunk| chunk.data.iter().copied())
        .collect();
    let (rate, channels) = layout_hints(headers, capture);
    // A cancelled raw stream is intentionally partial: report what arrived
    // rather than rejecting it as a truncated payload.
    let metrics = packet_metrics(
        &data,
        &format,
        rate,
        channels,
        None,
        expected_complete,
        true,
        measured_seconds,
    )?;
    let mut outgoing = OutputMedia {
        modality: "audio".into(),
        data: bytes::Bytes::from(data),
        format: Some(format.clone()),
        ..Default::default()
    };
    let mut derived = DerivedAudioMetrics {
        samples: metrics.samples,
        seconds: metrics.seconds,
        bytes: Some(Sourced::new(
            outgoing.data.len() as u64,
            MetricValueSource::PayloadLayout,
        )),
        ttfp_ms: None,
        rtf: None,
        underrun_seconds: None,
        continuity_ok: None,
    };

    if let Some(layout) = metrics.layout {
        let arrivals: Vec<f64> = chunks.iter().map(|chunk| chunk.arrival_s).collect();
        let sizes: Vec<usize> = chunks.iter().map(|chunk| chunk.data.len()).collect();
        if let Some((times, byte_sizes)) = playable_timings(
            &arrivals,
            &sizes,
            layout.header_bytes,
            PCM16_BYTES_PER_SAMPLE * layout.channels as usize,
        ) {
            if let Some(first) = times.first() {
                derived.ttfp_ms = Some(first * 1000.0);
            }
            if layout.frame_count > 0 {
                let continuity = compute_audio_continuity(
                    &times,
                    &byte_sizes,
                    layout.sample_rate,
                    PCM16_BYTES_PER_SAMPLE,
                    layout.channels,
                    DEFAULT_AUDIO_UNDERRUN_THRESHOLD_SEC,
                );
                derived.underrun_seconds = Some(continuity.max_underrun_seconds);
                derived.continuity_ok = Some(continuity.is_continuous);
            }
            let last_abs = times
                .last()
                .map(|time| timings.request_start.unwrap_or(0.0) + *time);
            derived.rtf = derive_rtf(timings, last_abs, derived.seconds.map(|value| value.value));
        }
    }
    if derived.rtf.is_none() {
        derived.rtf = derive_rtf(timings, None, derived.seconds.map(|value| value.value));
    }
    outgoing.audio_samples = derived.samples.map(|value| value.value);
    outgoing.audio_seconds = derived.seconds.map(|value| value.value);
    Ok(FinalizedAudio {
        media: vec![outgoing],
        metrics: derived,
        audio_only: false,
        transcript_text: None,
    })
}

fn finalize_sse(
    capture: &AudioCapture,
    events: &[CapturedEvent],
    timings: &RequestTimings,
    expected_complete: bool,
    measured_seconds: Option<f64>,
) -> Result<FinalizedAudio, AudioError> {
    if capture.speech {
        return finalize_speech_sse(
            capture,
            events,
            timings,
            expected_complete,
            measured_seconds,
        );
    }
    finalize_chat_sse(
        capture,
        events,
        timings,
        expected_complete,
        measured_seconds,
    )
}

/// Assemble `/v1/audio/speech` SSE deltas into one payload.
///
/// Delta events concatenate in arrival order; `SpeechDone` supplies usage and
/// duration. A missing done marker is an error only when `expected_complete`;
/// a cancelled request reports the bytes received so far.
fn finalize_speech_sse(
    capture: &AudioCapture,
    events: &[CapturedEvent],
    timings: &RequestTimings,
    expected_complete: bool,
    measured_seconds: Option<f64>,
) -> Result<FinalizedAudio, AudioError> {
    let mut chunks: Vec<(f64, Vec<u8>)> = Vec::new();
    let mut format = capture.requested_format.to_ascii_lowercase();
    let mut rate = capture.sample_rate_hint;
    let mut channels = capture.channels_hint;
    let mut done = false;
    for event in events {
        match event {
            CapturedEvent::SpeechDelta {
                arrival_s,
                audio_base64,
                format: event_format,
                sample_rate,
                channels: event_channels,
            } => {
                let data = decode_base64(audio_base64)?;
                if let Some(event_format) = event_format {
                    format = event_format.to_ascii_lowercase();
                }
                rate = sample_rate.or(rate);
                channels = event_channels.or(channels);
                chunks.push((*arrival_s, data));
            }
            CapturedEvent::SpeechDone { .. } => done = true,
            CapturedEvent::SpeechError { message } => {
                return Err(AudioError::Unusable(message.clone()));
            }
            _ => {}
        }
    }
    if expected_complete && !done {
        return Err(AudioError::Unusable(
            "speech stream ended before speech.audio.done".into(),
        ));
    }
    if chunks.is_empty() {
        if expected_complete {
            return Err(AudioError::Unusable(
                "backend resolved with empty audio payload".into(),
            ));
        }
        return Ok(FinalizedAudio::default());
    }
    let data: Vec<u8> = chunks
        .iter()
        .flat_map(|(_, chunk)| chunk.iter().copied())
        .collect();
    let metrics = packet_metrics(
        &data,
        &format,
        rate,
        channels,
        None,
        done,
        true,
        measured_seconds,
    )?;
    let mut outgoing = OutputMedia {
        modality: "audio".into(),
        data: bytes::Bytes::from(data),
        format: Some(format),
        ..Default::default()
    };
    let mut derived = DerivedAudioMetrics {
        samples: metrics.samples,
        seconds: metrics.seconds,
        bytes: Some(Sourced::new(
            outgoing.data.len() as u64,
            MetricValueSource::PayloadLayout,
        )),
        ttfp_ms: None,
        rtf: None,
        underrun_seconds: None,
        continuity_ok: None,
    };
    if let Some(layout) = metrics.layout {
        let arrivals: Vec<f64> = chunks.iter().map(|(arrival, _)| *arrival).collect();
        let sizes: Vec<usize> = chunks.iter().map(|(_, chunk)| chunk.len()).collect();
        if let Some((times, byte_sizes)) = playable_timings(
            &arrivals,
            &sizes,
            layout.header_bytes,
            PCM16_BYTES_PER_SAMPLE * layout.channels as usize,
        ) {
            if let Some(first) = times.first() {
                derived.ttfp_ms = Some(first * 1000.0);
            }
            if done && layout.frame_count > 0 {
                let continuity = compute_audio_continuity(
                    &times,
                    &byte_sizes,
                    layout.sample_rate,
                    PCM16_BYTES_PER_SAMPLE,
                    layout.channels,
                    DEFAULT_AUDIO_UNDERRUN_THRESHOLD_SEC,
                );
                derived.underrun_seconds = Some(continuity.max_underrun_seconds);
                derived.continuity_ok = Some(continuity.is_continuous);
            }
            let last_abs = times
                .last()
                .map(|time| timings.request_start.unwrap_or(0.0) + *time);
            derived.rtf = derive_rtf(timings, last_abs, derived.seconds.map(|value| value.value));
        }
    }
    if derived.rtf.is_none() {
        derived.rtf = derive_rtf(timings, None, derived.seconds.map(|value| value.value));
    }
    outgoing.audio_samples = derived.samples.map(|value| value.value);
    outgoing.audio_seconds = derived.seconds.map(|value| value.value);
    Ok(FinalizedAudio {
        media: vec![outgoing],
        metrics: derived,
        audio_only: false,
        transcript_text: None,
    })
}

/// Assemble chat-completions audio deltas and derive audio metrics.
///
/// Audio arrives either as a base64 chunk, a transcript-only event, or a
/// metadata-bearing object. Events are ordered and cross-checked against the
/// protocol (choice index, done marker), then decoded into one payload; the
/// transcript is attached when the server provided one.
fn finalize_chat_sse(
    capture: &AudioCapture,
    events: &[CapturedEvent],
    timings: &RequestTimings,
    expected_complete: bool,
    measured_seconds: Option<f64>,
) -> Result<FinalizedAudio, AudioError> {
    let mut packets: Vec<Packet> = Vec::new();
    let mut choice_finished = false;
    let mut done = false;
    let mut ids: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
    let mut expirations: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
    let mut transcripts: std::collections::HashMap<u32, Vec<String>> =
        std::collections::HashMap::new();

    for event in events {
        match event {
            CapturedEvent::ChatChoiceFinished => choice_finished = true,
            CapturedEvent::ChatDone => done = true,
            CapturedEvent::ChatAudio {
                arrival_s,
                choice_index,
                data_base64,
                audio,
                metadata,
                malformed,
            } => {
                if let Some(message) = malformed {
                    return Err(AudioError::Unusable(message.clone()));
                }
                if let Some(audio) = audio {
                    if let Some(id) = &audio.id {
                        ids.insert(*choice_index, id.clone());
                    }
                    if let Some(expires_at) = audio.expires_at {
                        expirations.insert(*choice_index, expires_at);
                    }
                    if let Some(transcript) = &audio.transcript {
                        transcripts
                            .entry(*choice_index)
                            .or_default()
                            .push(transcript.clone());
                    }
                }
                let Some(encoded) = data_base64 else {
                    continue;
                };
                let data = decode_base64(encoded)?;
                if data.is_empty() {
                    return Err(AudioError::Unusable(
                        "message.audio.data decoded to empty audio bytes".into(),
                    ));
                }
                let metadata = metadata.clone().filter(metadata_complete);
                let format = audio
                    .as_ref()
                    .and_then(|audio| audio.format.clone())
                    .or_else(|| metadata.as_ref().and_then(|m| m.format.clone()))
                    .unwrap_or_else(|| capture.requested_format.clone())
                    .to_ascii_lowercase();
                let rate = metadata
                    .as_ref()
                    .and_then(|m| m.sample_rate_hz)
                    .or(capture.sample_rate_hint);
                let channels = metadata
                    .as_ref()
                    .and_then(|m| m.channels)
                    .or(capture.channels_hint);
                let metrics = packet_metrics(
                    &data,
                    &format,
                    rate,
                    channels,
                    metadata.as_ref(),
                    true,
                    capture.streaming,
                    measured_seconds,
                )?;
                let mut media = OutputMedia {
                    modality: "audio".into(),
                    data: bytes::Bytes::from(data),
                    format: Some(format),
                    choice_index: Some(*choice_index),
                    sample_rate: metrics.sample_rate,
                    channels: metrics.channels,
                    audio_samples: metrics.samples.map(|value| value.value),
                    audio_seconds: metrics.seconds.map(|value| value.value),
                    ..Default::default()
                };
                if let Some(audio) = audio {
                    media.id = audio.id.clone();
                    media.expires_at = audio.expires_at;
                }
                packets.push(Packet {
                    bytes: media.data.len() as u64,
                    media,
                    samples: metrics.samples,
                    seconds: metrics.seconds,
                    sample_rate: metrics.sample_rate,
                    channels: metrics.channels,
                    arrival_s: Some(*arrival_s),
                });
            }
            _ => {}
        }
    }

    if expected_complete
        && capture.streaming
        && (capture.audio_requested || !packets.is_empty())
        && !(choice_finished && done)
    {
        return Err(AudioError::Unusable(
            "chat audio stream ended without both a choice finish_reason and the [DONE] marker"
                .into(),
        ));
    }

    if packets.is_empty() {
        let transcript_text = transcripts
            .values()
            .map(|parts| parts.concat())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("");
        if transcript_text.is_empty() {
            if capture.audio_requested {
                return Err(AudioError::Unusable(
                    "backend resolved with empty audio payload".into(),
                ));
            }
            return Ok(FinalizedAudio::default());
        }
        return Ok(FinalizedAudio {
            media: Vec::new(),
            metrics: DerivedAudioMetrics::default(),
            audio_only: false,
            transcript_text: Some(transcript_text),
        });
    }

    attach_chat_metadata(capture, &mut packets, &ids, &expirations, &mut transcripts);
    let unattached_transcripts = transcripts
        .values()
        .map(|parts| parts.concat())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("");

    let total_bytes: u64 = packets.iter().map(|packet| packet.bytes).sum();
    let all_samples = packets
        .iter()
        .map(|packet| packet.samples)
        .collect::<Option<Vec<_>>>()
        .map(|values| values.iter().map(|value| value.value).sum::<u64>());
    let all_seconds = packets
        .iter()
        .map(|packet| packet.seconds)
        .collect::<Option<Vec<_>>>()
        .map(|values| values.iter().map(|value| value.value).sum::<f64>());

    let mut derived = DerivedAudioMetrics {
        samples: all_samples.map(|value| Sourced::new(value, MetricValueSource::PayloadLayout)),
        seconds: all_seconds.map(|value| Sourced::new(value, MetricValueSource::PayloadLayout)),
        bytes: Some(Sourced::new(total_bytes, MetricValueSource::PayloadLayout)),
        ..Default::default()
    };
    if capture.streaming {
        derived.ttfp_ms = packets
            .first()
            .and_then(|packet| packet.arrival_s)
            .map(|arrival| arrival * 1000.0);
        let last_abs = packets
            .last()
            .and_then(|packet| packet.arrival_s)
            .map(|arrival| timings.request_start.unwrap_or(0.0) + arrival);
        derived.rtf = derive_rtf(timings, last_abs, derived.seconds.map(|value| value.value));
        if let Some((underrun, continuous)) = chat_continuity(&packets) {
            derived.underrun_seconds = Some(underrun);
            derived.continuity_ok = Some(continuous);
        }
    } else {
        derived.rtf = derive_rtf(timings, None, derived.seconds.map(|value| value.value));
    }

    let media = packets.into_iter().map(|packet| packet.media).collect();
    Ok(FinalizedAudio {
        media,
        metrics: derived,
        audio_only: false,
        transcript_text: (!unattached_transcripts.is_empty()).then_some(unattached_transcripts),
    })
}

fn attach_chat_metadata(
    _capture: &AudioCapture,
    packets: &mut [Packet],
    ids: &std::collections::HashMap<u32, String>,
    expirations: &std::collections::HashMap<u32, f64>,
    transcripts: &mut std::collections::HashMap<u32, Vec<String>>,
) {
    for packet in packets.iter_mut() {
        let choice = packet.media.choice_index.unwrap_or(0);
        if let Some(id) = ids.get(&choice) {
            if packet.media.id.is_none() {
                packet.media.id = Some(id.clone());
            }
        }
        if let Some(expires_at) = expirations.get(&choice) {
            if packet.media.id.is_none() || packet.media.id.as_ref() == ids.get(&choice) {
                packet.media.expires_at = Some(*expires_at);
            }
        }
    }
    let choices: Vec<u32> = packets
        .iter()
        .filter_map(|packet| packet.media.choice_index)
        .collect();
    for choice in choices {
        let Some(parts) = transcripts.remove(&choice) else {
            continue;
        };
        let transcript = parts.concat();
        if transcript.is_empty() {
            continue;
        }
        let mut first = true;
        for packet in packets
            .iter_mut()
            .filter(|packet| packet.media.choice_index == Some(choice))
        {
            if first {
                packet.media.transcript = Some(transcript.clone());
                first = false;
            } else {
                packet.media.transcript = None;
            }
        }
    }
}

fn chat_continuity(packets: &[Packet]) -> Option<(f64, bool)> {
    let mut by_choice: std::collections::HashMap<u32, Vec<&Packet>> =
        std::collections::HashMap::new();
    for packet in packets {
        by_choice
            .entry(packet.media.choice_index.unwrap_or(0))
            .or_default()
            .push(packet);
    }
    let mut max_underrun: f64 = 0.0;
    let mut all_continuous = true;
    for group in by_choice.values() {
        let first = group.first()?;
        let sample_rate = first.sample_rate?;
        let channels = first.channels?;
        if sample_rate == 0 || channels == 0 {
            return None;
        }
        let mut times = Vec::with_capacity(group.len());
        let mut sizes = Vec::with_capacity(group.len());
        for packet in group {
            if packet.sample_rate != Some(sample_rate)
                || packet.channels != Some(channels)
                || packet.samples.is_none_or(|samples| samples.value == 0)
            {
                return None;
            }
            let samples = packet.samples?.value;
            times.push(packet.arrival_s?);
            sizes.push(samples as usize * channels as usize * PCM16_BYTES_PER_SAMPLE);
        }
        let continuity = compute_audio_continuity(
            &times,
            &sizes,
            sample_rate,
            PCM16_BYTES_PER_SAMPLE,
            channels,
            DEFAULT_AUDIO_UNDERRUN_THRESHOLD_SEC,
        );
        max_underrun = max_underrun.max(continuity.max_underrun_seconds);
        all_continuous = all_continuous && continuity.is_continuous;
    }
    Some((max_underrun, all_continuous))
}

#[allow(clippy::too_many_arguments)]
fn packet_metrics(
    data: &[u8],
    format: &str,
    sample_rate: Option<u32>,
    channels: Option<u32>,
    metadata: Option<&AudioMetadata>,
    complete: bool,
    allow_unknown_length: bool,
    measured_seconds: Option<f64>,
) -> Result<PacketMetrics, AudioError> {
    if let Some(metadata) = metadata {
        if metadata_complete(metadata) {
            let rate = metadata.sample_rate_hz;
            let channels = metadata.channels;
            let frames = metadata.frame_count;
            let seconds = match (frames, rate) {
                (Some(frames), Some(rate)) if rate > 0 => Some(frames as f64 / rate as f64),
                _ => None,
            };
            return Ok(PacketMetrics {
                samples: frames.map(|frames| Sourced::new(frames, MetricValueSource::Server)),
                seconds: seconds.map(|seconds| Sourced::new(seconds, MetricValueSource::Server)),
                sample_rate: rate,
                channels,
                layout: None,
            });
        }
    }

    if let Some(layout) = pcm16_layout(
        format,
        data,
        sample_rate,
        channels,
        complete,
        allow_unknown_length,
    )? {
        let seconds = layout.frame_count as f64 / layout.sample_rate as f64;
        return Ok(PacketMetrics {
            samples: Some(Sourced::new(
                layout.frame_count,
                MetricValueSource::PayloadLayout,
            )),
            seconds: Some(Sourced::new(seconds, MetricValueSource::PayloadLayout)),
            sample_rate: Some(layout.sample_rate),
            channels: Some(layout.channels),
            layout: Some(layout),
        });
    }

    if complete && (format == "pcm" || format == "pcm16") {
        if !data.len().is_multiple_of(PCM16_BYTES_PER_SAMPLE) {
            return Err(AudioError::Unusable("incomplete PCM16 sample".into()));
        }
        if let Some(channels) = channels {
            if channels > 0
                && !data
                    .len()
                    .is_multiple_of(PCM16_BYTES_PER_SAMPLE * channels as usize)
            {
                return Err(AudioError::Unusable("incomplete PCM16 frame".into()));
            }
        }
        return Ok(PacketMetrics {
            samples: None,
            seconds: measured_seconds
                .map(|seconds| Sourced::new(seconds, MetricValueSource::Server)),
            sample_rate,
            channels,
            layout: None,
        });
    }

    if complete {
        match decode_with_metadata(data, Some(format)) {
            Ok(decoded) => {
                return Ok(PacketMetrics {
                    samples: Some(Sourced::new(decoded.frames, MetricValueSource::Decoder)),
                    seconds: Some(Sourced::new(decoded.seconds, MetricValueSource::Decoder)),
                    sample_rate: Some(decoded.sample_rate),
                    channels: Some(decoded.channels),
                    layout: None,
                });
            }
            Err(err) => {
                if measured_seconds.is_none() {
                    return Err(AudioError::Unusable(format!(
                        "audio decoding failed: {err}"
                    )));
                }
            }
        }
    }

    Ok(PacketMetrics {
        samples: None,
        seconds: measured_seconds.map(|seconds| Sourced::new(seconds, MetricValueSource::Server)),
        sample_rate,
        channels,
        layout: None,
    })
}

fn metadata_complete(metadata: &AudioMetadata) -> bool {
    metadata
        .format
        .as_deref()
        .is_some_and(|format| !format.is_empty())
        && metadata.sample_rate_hz.is_some_and(|rate| rate > 0)
        && metadata.frame_count.is_some()
        && metadata.channels.is_some_and(|channels| channels > 0)
}

/// Group chunks by when they complete playable PCM frames.
fn playable_timings(
    arrivals: &[f64],
    sizes: &[usize],
    header_bytes: usize,
    bytes_per_frame: usize,
) -> Option<(Vec<f64>, Vec<usize>)> {
    if bytes_per_frame == 0 || arrivals.len() != sizes.len() {
        return None;
    }
    let mut header_remaining = header_bytes;
    let mut pending_frame_bytes = 0usize;
    let mut times = Vec::new();
    let mut playable_sizes = Vec::new();
    for (arrival, size) in arrivals.iter().zip(sizes.iter()) {
        let skipped = header_remaining.min(*size);
        header_remaining -= skipped;
        let pcm_bytes = size - skipped;
        let available = pending_frame_bytes + pcm_bytes;
        let playable = available - available % bytes_per_frame;
        pending_frame_bytes = available - playable;
        if playable == 0 {
            continue;
        }
        times.push(*arrival);
        playable_sizes.push(playable);
    }
    Some((times, playable_sizes))
}

fn layout_hints(
    headers: &BTreeMap<String, String>,
    capture: &AudioCapture,
) -> (Option<u32>, Option<u32>) {
    let rate = header_u32(headers, "x-audio-sample-rate").or(capture.sample_rate_hint);
    let channels = header_u32(headers, "x-audio-channels").or(capture.channels_hint);
    (rate, channels)
}

fn header_u32(headers: &BTreeMap<String, String>, name: &str) -> Option<u32> {
    headers
        .get(name)?
        .trim()
        .parse()
        .ok()
        .filter(|value| *value > 0)
}

fn derive_rtf(
    timings: &RequestTimings,
    last_audio_abs: Option<f64>,
    seconds: Option<f64>,
) -> Option<f64> {
    let seconds = seconds?;
    if seconds <= 0.0 {
        return None;
    }
    let start = timings.request_start?;
    let end = last_audio_abs.or(timings.request_end)?;
    Some((end - start) / seconds)
}

fn decode_base64(text: &str) -> Result<Vec<u8>, AudioError> {
    STANDARD
        .decode(text)
        .map_err(|err| AudioError::Unusable(format!("audio payload is not valid base64: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use guidellm_schemas::{AudioCapture, CapturedChatAudio, CapturedEvent, RequestTimings};

    fn timings(start: f64, end: f64) -> RequestTimings {
        RequestTimings {
            request_start: Some(start),
            request_end: Some(end),
            ..Default::default()
        }
    }

    fn wav(seconds: f64, rate: u32) -> Vec<u8> {
        let pcm = vec![0u8; (rate as f64 * seconds).round() as usize * 2];
        guidellm_audio::encode_pcm16_wav(&pcm, rate, 1).expect("wav")
    }

    fn capture(mode: CaptureMode) -> AudioCapture {
        AudioCapture {
            mode,
            sample_rate_hint: None,
            channels_hint: None,
            requested_format: "wav".into(),
            stream_format: None,
            audio_requested: false,
            streaming: false,
            speech: true,
        }
    }

    /// Non-streaming speech derives samples, seconds, and RTF from the WAV.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn non_streaming_speech_metrics() {
        let capture_ctx = capture(CaptureMode::Body {
            data: bytes::Bytes::from(wav(0.1, 16_000)),
            headers: BTreeMap::new(),
        });
        let finalized =
            finalize_audio(capture_ctx, &timings(10.0, 10.1), true, None).expect("finalize");
        assert_eq!(finalized.media.len(), 1);
        assert_eq!(finalized.metrics.resolved_samples(), Some(1600));
        assert!((finalized.metrics.resolved_seconds().unwrap() - 0.1).abs() < 1e-9);
        assert!((finalized.metrics.rtf.unwrap() - 1.0).abs() < 1e-9);
        assert!(finalized.metrics.ttfp_ms.is_none());
    }

    /// Raw PCM streaming computes TTFP and continuity from chunk arrivals.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn raw_streaming_speech_metrics() {
        let pcm = vec![0u8; 800 * 2];
        let mut headers = BTreeMap::new();
        headers.insert("x-audio-sample-rate".into(), "16000".into());
        headers.insert("x-audio-channels".into(), "1".into());
        let capture_ctx = AudioCapture {
            mode: CaptureMode::Raw {
                chunks: vec![
                    CapturedChunk {
                        arrival_s: 0.0,
                        data: bytes::Bytes::from(pcm.clone()),
                    },
                    CapturedChunk {
                        arrival_s: 0.05,
                        data: bytes::Bytes::from(pcm),
                    },
                ],
                headers,
            },
            requested_format: "pcm".into(),
            streaming: true,
            ..capture(CaptureMode::Sse { events: Vec::new() })
        };
        let finalized =
            finalize_audio(capture_ctx, &timings(10.0, 10.1), true, None).expect("finalize");
        assert_eq!(finalized.metrics.resolved_samples(), Some(1600));
        assert!((finalized.metrics.resolved_seconds().unwrap() - 0.1).abs() < 1e-9);
        assert_eq!(finalized.metrics.ttfp_ms, Some(0.0));
        assert_eq!(finalized.metrics.continuity_ok, Some(true));
    }

    /// Chat SSE keeps per-packet media and requires finish_reason plus [DONE].
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn chat_stream_packets_and_protocol() {
        let packet = wav(0.05, 16_000);
        let metadata = AudioMetadata {
            format: Some("wav".into()),
            sample_rate_hz: Some(16_000),
            frame_count: Some(800),
            channels: Some(1),
        };
        let events = vec![
            CapturedEvent::ChatAudio {
                arrival_s: 0.0,
                choice_index: 0,
                data_base64: Some(STANDARD.encode(&packet)),
                audio: Some(CapturedChatAudio {
                    id: Some("audio-1".into()),
                    transcript: Some("hello".into()),
                    expires_at: None,
                    format: Some("wav".into()),
                }),
                metadata: Some(metadata.clone()),
                malformed: None,
            },
            CapturedEvent::ChatAudio {
                arrival_s: 0.05,
                choice_index: 0,
                data_base64: Some(STANDARD.encode(&packet)),
                audio: None,
                metadata: Some(metadata),
                malformed: None,
            },
            CapturedEvent::ChatChoiceFinished,
            CapturedEvent::ChatDone,
        ];
        let capture_ctx = AudioCapture {
            mode: CaptureMode::Sse { events },
            requested_format: "wav".into(),
            streaming: true,
            speech: false,
            ..capture(CaptureMode::Sse { events: Vec::new() })
        };
        let finalized =
            finalize_audio(capture_ctx, &timings(10.0, 10.1), true, None).expect("finalize");
        assert_eq!(finalized.media.len(), 2);
        assert_eq!(finalized.media[0].transcript.as_deref(), Some("hello"));
        assert_eq!(finalized.media[1].transcript, None);
        assert_eq!(finalized.metrics.resolved_samples(), Some(1600));
        assert_eq!(finalized.metrics.continuity_ok, Some(true));

        let incomplete = AudioCapture {
            mode: CaptureMode::Sse {
                events: vec![CapturedEvent::ChatChoiceFinished],
            },
            requested_format: "wav".into(),
            streaming: true,
            speech: false,
            audio_requested: true,
            ..capture(CaptureMode::Sse { events: Vec::new() })
        };
        assert!(finalize_audio(incomplete, &timings(10.0, 10.1), true, None).is_err());
    }
}
