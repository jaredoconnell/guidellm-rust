//! Codec adapters: pure-Rust MP3/FLAC encoding and Symphonia decoding.

use std::io::Cursor;

use flacenc::component::BitRepr;
use flacenc::error::Verify;
use guidellm_schemas::AudioFormat;
use rusty_mp3::{Mp3Encoder, Mp3EncoderConfig};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::{encode_pcm16_wav, AudioError};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodedAudio {
    pub frames: u64,
    pub sample_rate: u32,
    pub channels: u32,
    pub seconds: f64,
}

/// Decode a compressed audio payload just enough to count frames and duration.
///
/// Symphonia probes the container (using `format_hint` only as a hint), then
/// decodes every packet to sum frame counts. Probe/setup failures are fatal;
/// per-packet IO or decode errors are skipped so one damaged frame does not
/// discard the whole clip. The reported rate/channels come from decoded
/// signaling, not the container header.
pub fn decode_with_metadata(
    data: &[u8],
    format_hint: Option<&str>,
) -> Result<DecodedAudio, AudioError> {
    if data.is_empty() {
        return Err(AudioError::Invalid("empty audio payload".into()));
    }
    let cursor = Cursor::new(data.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = format_hint.and_then(normalize_hint) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|err| AudioError::Codec(err.to_string()))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| AudioError::Codec("no audio track".into()))?;
    let codec_params = track
        .codec_params
        .as_ref()
        .ok_or_else(|| AudioError::Codec("missing codec parameters".into()))?
        .audio()
        .ok_or_else(|| AudioError::Codec("missing audio codec parameters".into()))?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(codec_params, &AudioDecoderOptions::default())
        .map_err(|err| AudioError::Codec(err.to_string()))?;
    let track_id = track.id;

    let mut frames: u64 = 0;
    let mut sample_rate = 0u32;
    let mut channels = 0u32;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => break,
            Err(err) => return Err(AudioError::Codec(err.to_string())),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = decoded.spec();
                sample_rate = spec.rate();
                channels = spec.channels().count() as u32;
                frames += decoded.frames() as u64;
            }
            // A single damaged packet is recoverable: keep counting the rest of
            // the stream rather than failing the whole clip.
            Err(SymphoniaError::IoError(_)) | Err(SymphoniaError::DecodeError(_)) => continue,
            Err(err) => return Err(AudioError::Codec(err.to_string())),
        }
    }

    if sample_rate == 0 || channels == 0 {
        return Err(AudioError::Codec(
            "decoder reported an invalid layout".into(),
        ));
    }
    Ok(DecodedAudio {
        frames,
        sample_rate,
        channels,
        seconds: frames as f64 / sample_rate as f64,
    })
}

fn normalize_hint(format: &str) -> Option<&'static str> {
    match format.to_ascii_lowercase().as_str() {
        "wav" => Some("wav"),
        "mp3" => Some("mp3"),
        "flac" => Some("flac"),
        "ogg" => Some("ogg"),
        "aac" => Some("aac"),
        "m4a" => Some("m4a"),
        _ => None,
    }
}

/// Encode interleaved little-endian PCM16 bytes.
pub fn encode_pcm16(
    pcm16: &[u8],
    sample_rate: u32,
    format: AudioFormat,
) -> Result<Vec<u8>, AudioError> {
    if sample_rate == 0 {
        return Err(AudioError::Invalid("sample_rate must be positive".into()));
    }
    match format {
        AudioFormat::Wav => encode_pcm16_wav(pcm16, sample_rate, 1),
        AudioFormat::Mp3 => encode_mp3(pcm16, sample_rate),
        AudioFormat::Flac => encode_flac(pcm16, sample_rate),
        AudioFormat::Ogg | AudioFormat::Aac => {
            Err(AudioError::UnsupportedSynthesis(format.as_str()))
        }
    }
}

fn encode_mp3(pcm16: &[u8], sample_rate: u32) -> Result<Vec<u8>, AudioError> {
    let samples = pcm16
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect::<Vec<_>>();
    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig::default());
    encoder
        .push_pcm_s16(&samples, 1, sample_rate)
        .map_err(|err| AudioError::Codec(err.to_string()))?;
    encoder.finish();
    let mut out = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => out.extend_from_slice(&packet),
            // `finish` was called, so Eof is the only expected terminal state.
            Err(rusty_mp3::Error::Eof) => break,
            Err(err) => return Err(AudioError::Codec(err.to_string())),
        }
    }
    Ok(out)
}

fn encode_flac(pcm16: &[u8], sample_rate: u32) -> Result<Vec<u8>, AudioError> {
    let samples = pcm16
        .chunks_exact(2)
        .map(|chunk| i32::from(i16::from_le_bytes([chunk[0], chunk[1]])))
        .collect::<Vec<_>>();
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, err)| AudioError::Codec(err.to_string()))?;
    let source = flacenc::source::MemSource::from_samples(&samples, 1, 16, sample_rate as usize);
    let block_size = config.block_size.min(samples.len().max(16));
    let stream = flacenc::encode_with_fixed_block_size(&config, source, block_size)
        .map_err(|err| AudioError::Codec(err.to_string()))?;
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|err| AudioError::Codec(err.to_string()))?;
    Ok(sink.as_slice().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcm(sample_rate: u32, seconds: f64) -> Vec<u8> {
        vec![0u8; (sample_rate as f64 * seconds).round() as usize * 2]
    }

    /// WAV, MP3, and FLAC encode then decode with the expected layout.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn pure_rust_codecs_roundtrip() {
        for format in [AudioFormat::Wav, AudioFormat::Mp3, AudioFormat::Flac] {
            let encoded = encode_pcm16(&pcm(16_000, 0.2), 16_000, format).expect("encode");
            let decoded = decode_with_metadata(&encoded, Some(format.as_str()))
                .unwrap_or_else(|err| panic!("{format:?} decode failed: {err}"));
            assert_eq!(decoded.sample_rate, 16_000);
            assert_eq!(decoded.channels, 1);
            assert!(decoded.frames > 0);
            assert!(decoded.seconds > 0.0);
        }
    }

    /// OGG and AAC synthesis is rejected without a C toolchain.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn unsupported_synthesis_errors() {
        for format in [AudioFormat::Ogg, AudioFormat::Aac] {
            assert!(matches!(
                encode_pcm16(&pcm(16_000, 0.1), 16_000, format),
                Err(AudioError::UnsupportedSynthesis(_))
            ));
        }
    }
}
