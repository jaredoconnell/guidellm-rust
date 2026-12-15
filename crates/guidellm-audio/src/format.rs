//! PCM16 / WAV layout parsing and encoding.

use std::io::Cursor;

use hound::{SampleFormat, WavSpec, WavWriter};

use crate::AudioError;

/// Bytes per PCM16 sample.
pub const PCM16_BYTES_PER_SAMPLE: usize = 2;
/// Standard canonical PCM16 WAV header length.
pub const PCM_WAV_HEADER_SIZE: usize = 44;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pcm16Layout {
    pub sample_rate: u32,
    pub channels: u32,
    /// Leading container bytes (e.g. the WAV header) excluded from frames.
    pub header_bytes: usize,
    pub frame_count: u64,
}

/// Return the PCM16 layout for `format`, or `None` for non-PCM formats or an
/// incomplete/unknown layout.
///
/// `complete=false` is used for streaming WAV headers, where declared sizes may
/// still be unknown; pass `allow_unknown_length=true` to accept 0xFFFFFFFF.
pub fn pcm16_layout(
    format: &str,
    data: &[u8],
    sample_rate_hint: Option<u32>,
    channels_hint: Option<u32>,
    complete: bool,
    allow_unknown_length: bool,
) -> Result<Option<Pcm16Layout>, AudioError> {
    let format = format.to_ascii_lowercase();
    let (sample_rate, channels, header_bytes, payload_bytes) = if format == "wav" {
        let Some(parsed) = wav_pcm16_payload(data, complete, allow_unknown_length)? else {
            return Ok(None);
        };
        (
            parsed.sample_rate,
            parsed.channels,
            parsed.payload_start,
            parsed.payload_len,
        )
    } else if format == "pcm" || format == "pcm16" {
        let Some(sample_rate) = sample_rate_hint else {
            return Ok(None);
        };
        let Some(channels) = channels_hint else {
            return Ok(None);
        };
        (sample_rate, channels, 0, data.len())
    } else {
        return Ok(None);
    };

    if sample_rate == 0 || channels == 0 {
        return Ok(None);
    }
    if complete && format != "wav" && !payload_bytes.is_multiple_of(PCM16_BYTES_PER_SAMPLE) {
        return Err(AudioError::Unusable("incomplete PCM16 sample".into()));
    }
    let bytes_per_frame = PCM16_BYTES_PER_SAMPLE * channels as usize;
    if !payload_bytes.is_multiple_of(bytes_per_frame) {
        if complete {
            return Err(AudioError::Unusable("incomplete PCM16 frame".into()));
        }
        return Ok(None);
    }

    Ok(Some(Pcm16Layout {
        sample_rate,
        channels,
        header_bytes,
        frame_count: (payload_bytes / bytes_per_frame) as u64,
    }))
}

struct WavPayload {
    sample_rate: u32,
    channels: u32,
    payload_start: usize,
    payload_len: usize,
}

fn read_u16(data: &[u8], offset: usize) -> Option<u16> {
    data.get(offset..offset + 2)
        .and_then(|slice| slice.try_into().ok())
        .map(u16::from_le_bytes)
}

fn read_u32(data: &[u8], offset: usize) -> Option<u32> {
    data.get(offset..offset + 4)
        .and_then(|slice| slice.try_into().ok())
        .map(u32::from_le_bytes)
}

/// Walk RIFF chunks until the `data` chunk and return its payload layout.
///
/// Only canonical 16-bit PCM is accepted; other encodings (`WAVE_FORMAT_EXTENSIBLE`,
/// float, etc.) return `None`. `complete` distinguishes a finished payload from a
/// streaming prefix: truncation or a missing `data` chunk is `Unusable` when
/// complete, but merely "not decidable yet" (`None`) while streaming.
/// `allow_unknown_length` permits the `0xFFFFFFFF` sentinel used by writers that
/// do not know the final size yet.
fn wav_pcm16_payload(
    data: &[u8],
    complete: bool,
    allow_unknown_length: bool,
) -> Result<Option<WavPayload>, AudioError> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Ok(None);
    }

    let mut sample_rate = None;
    let mut channels = None;
    let mut pos = 12usize;
    // Each chunk is an 8-byte header (id + size) followed by its payload and a
    // pad byte when the payload length is odd.
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = read_u32(data, pos + 4).unwrap_or(0) as usize;
        let chunk_data = pos + 8;

        if id == b"fmt " {
            if size < 16 || chunk_data + 16 > data.len() {
                return if complete {
                    Err(AudioError::Unusable("truncated WAV fmt chunk".into()))
                } else {
                    Ok(None)
                };
            }
            let audio_format = read_u16(data, chunk_data).unwrap_or(0);
            let chunk_channels = read_u16(data, chunk_data + 2).unwrap_or(0) as u32;
            let chunk_rate = read_u32(data, chunk_data + 4).unwrap_or(0);
            let bits = read_u16(data, chunk_data + 14).unwrap_or(0);
            if audio_format != 1 || bits != 16 || chunk_channels == 0 || chunk_rate == 0 {
                return Ok(None);
            }
            sample_rate = Some(chunk_rate);
            channels = Some(chunk_channels);
        } else if id == b"data" {
            let (Some(sample_rate), Some(channels)) = (sample_rate, channels) else {
                return if complete {
                    Err(AudioError::Unusable(
                        "WAV data chunk before fmt chunk".into(),
                    ))
                } else {
                    Ok(None)
                };
            };
            // A declared size past the end means either a truncated final stream
            // or an in-progress write; for streaming, count the bytes we have.
            let payload_len = if size == u32::MAX as usize {
                if !allow_unknown_length {
                    return Ok(None);
                }
                data.len().saturating_sub(chunk_data)
            } else if chunk_data + size > data.len() {
                if complete {
                    return Err(AudioError::Unusable("truncated WAV data chunk".into()));
                }
                data.len().saturating_sub(chunk_data)
            } else {
                size
            };
            return Ok(Some(WavPayload {
                sample_rate,
                channels,
                payload_start: chunk_data,
                payload_len,
            }));
        }

        // Skip the chunk plus its pad byte. Unknown sizes cannot be skipped.
        if size == u32::MAX as usize && id != b"data" {
            return if complete {
                Err(AudioError::Unusable("unknown WAV chunk length".into()))
            } else {
                Ok(None)
            };
        }
        let advance = 8usize.saturating_add(size).saturating_add(size & 1);
        let Some(next) = pos.checked_add(advance) else {
            return Ok(None);
        };
        if next > data.len() {
            return if complete {
                Err(AudioError::Unusable("truncated WAV chunk".into()))
            } else {
                Ok(None)
            };
        }
        pos = next;
    }

    if complete {
        Err(AudioError::Unusable("missing WAV data chunk".into()))
    } else {
        Ok(None)
    }
}

/// Encode little-endian PCM16 bytes as a canonical mono/multichannel WAV.
pub fn encode_pcm16_wav(
    pcm16: &[u8],
    sample_rate: u32,
    channels: u32,
) -> Result<Vec<u8>, AudioError> {
    if sample_rate == 0 || channels == 0 {
        return Err(AudioError::Invalid(
            "sample_rate and channels must be positive".into(),
        ));
    }
    if !pcm16.len().is_multiple_of(PCM16_BYTES_PER_SAMPLE) {
        return Err(AudioError::Invalid(
            "PCM16 payload has an odd byte length".into(),
        ));
    }
    let spec = WavSpec {
        channels: u16::try_from(channels)
            .map_err(|_| AudioError::Invalid("channel count too large".into()))?,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer =
            WavWriter::new(&mut cursor, spec).map_err(|err| AudioError::Codec(err.to_string()))?;
        for chunk in pcm16.chunks_exact(2) {
            let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
            writer
                .write_sample(sample)
                .map_err(|err| AudioError::Codec(err.to_string()))?;
        }
        writer
            .finalize()
            .map_err(|err| AudioError::Codec(err.to_string()))?;
    }
    Ok(cursor.into_inner())
}

/// Alias used when replaying raw PCM history.
pub fn wrap_pcm16_in_wav(
    pcm16: &[u8],
    sample_rate: u32,
    channels: u32,
) -> Result<Vec<u8>, AudioError> {
    encode_pcm16_wav(pcm16, sample_rate, channels)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encoded WAV parses back to the same layout.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn wav_roundtrip_layout() {
        let pcm = vec![0u8; 1600 * PCM16_BYTES_PER_SAMPLE];
        let wav = encode_pcm16_wav(&pcm, 16_000, 1).expect("wav");
        let layout = pcm16_layout("wav", &wav, None, None, true, false)
            .expect("parse")
            .expect("layout");
        assert_eq!(layout.sample_rate, 16_000);
        assert_eq!(layout.channels, 1);
        assert_eq!(layout.frame_count, 1600);
        assert_eq!(layout.header_bytes, PCM_WAV_HEADER_SIZE);
    }

    /// Headerless PCM uses the supplied layout hints and validates frames.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn pcm_layout_uses_hints_and_rejects_truncated_frames() {
        let layout = pcm16_layout("pcm", &[0u8; 4800], Some(24_000), Some(2), true, false)
            .expect("parse")
            .expect("layout");
        assert_eq!(layout.frame_count, 1200);
        assert_eq!(layout.header_bytes, 0);

        assert!(pcm16_layout("pcm", &[0u8; 3], Some(16_000), Some(1), true, false).is_err());
    }

    /// Truncated WAV data is rejected when the response is complete.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn truncated_wav_data_errors() {
        let mut wav = encode_pcm16_wav(&vec![0u8; 1600], 16_000, 1).expect("wav");
        wav.truncate(wav.len() - 100);
        assert!(pcm16_layout("wav", &wav, None, None, true, false).is_err());
    }
}
