//! Deterministic synthetic waveform generation.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use bytes::Bytes;
use guidellm_schemas::{AudioFormat, AudioInput, SyntheticAudioContent};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::{encode_pcm16, AudioError};

/// Parameters for one synthetic audio row.
#[derive(Debug, Clone, Copy)]
pub struct SyntheticAudioRequest {
    pub duration_seconds: f64,
    pub sample_rate: u32,
    pub content: SyntheticAudioContent,
    pub format: AudioFormat,
    pub seed: u64,
    pub row_index: u64,
}

pub fn synthesize_audio(request: SyntheticAudioRequest) -> Result<AudioInput, AudioError> {
    if request.duration_seconds <= 0.0 {
        return Err(AudioError::Invalid(
            "duration_seconds must be positive".into(),
        ));
    }
    if request.sample_rate == 0 {
        return Err(AudioError::Invalid("sample_rate must be positive".into()));
    }
    if !request.format.synthesis_supported() {
        return Err(AudioError::UnsupportedSynthesis(request.format.as_str()));
    }

    let num_samples =
        ((request.duration_seconds * request.sample_rate as f64).round() as u64).max(1);
    let seed = request
        .seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(request.row_index.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut rng = StdRng::seed_from_u64(seed);

    let mut pcm16 = Vec::with_capacity(num_samples as usize * 2);
    match request.content {
        SyntheticAudioContent::Silence => {
            pcm16.resize(num_samples as usize * 2, 0);
        }
        SyntheticAudioContent::Noise => {
            for _ in 0..num_samples {
                let value: f32 = rng.gen_range(-0.3..=0.3);
                pcm16.extend_from_slice(&to_pcm16(value));
            }
        }
        SyntheticAudioContent::Sine => {
            let frequency_hz: f64 = rng.gen_range(220.0..=880.0);
            let rate = request.sample_rate as f64;
            for index in 0..num_samples {
                let t = index as f64 / rate;
                let value = (0.3 * (2.0 * std::f64::consts::PI * frequency_hz * t).sin()) as f32;
                pcm16.extend_from_slice(&to_pcm16(value));
            }
        }
    }

    let encoded = encode_pcm16(&pcm16, request.sample_rate, request.format)?;
    let payload_base64 = STANDARD.encode(&encoded);
    let format = request.format.as_str().to_string();
    let file_name = format!(
        "synthetic_audio_{}_{}.{}",
        request.seed, request.row_index, format
    );
    let audio_seconds = num_samples as f64 / request.sample_rate as f64;

    Ok(AudioInput {
        audio_bytes: Some(encoded.len() as u64),
        data: Bytes::from(encoded),
        format: format.clone(),
        file_name: Some(file_name),
        mimetype: Some(format!("audio/{format}")),
        audio_samples: Some(num_samples),
        audio_seconds: Some(audio_seconds),
        transcript: None,
        payload_base64: Some(payload_base64),
    })
}

fn to_pcm16(value: f32) -> [u8; 2] {
    let clamped = value.clamp(-1.0, 1.0);
    let scaled = (clamped * 32767.0).round() as i16;
    scaled.to_le_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(row_index: u64, content: SyntheticAudioContent) -> SyntheticAudioRequest {
        SyntheticAudioRequest {
            duration_seconds: 0.2,
            sample_rate: 16_000,
            content,
            format: AudioFormat::Wav,
            seed: 81,
            row_index,
        }
    }

    /// Deterministic bytes per seed/row and the upstream-shaped metadata.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn synthesis_is_deterministic_and_metadata_matches() {
        let first = synthesize_audio(request(4, SyntheticAudioContent::Sine)).expect("synth");
        let second = synthesize_audio(request(4, SyntheticAudioContent::Sine)).expect("synth");
        let other = synthesize_audio(request(5, SyntheticAudioContent::Sine)).expect("synth");

        assert_eq!(first.data, second.data);
        assert_ne!(first.data, other.data);
        assert_eq!(first.audio_samples, Some(3200));
        assert_eq!(first.format, "wav");
        assert_eq!(first.mimetype.as_deref(), Some("audio/wav"));
        assert_eq!(first.file_name.as_deref(), Some("synthetic_audio_81_4.wav"));
        assert!(first.payload_base64.is_some());
    }

    /// Silence is all zero PCM and unsupported formats fail clearly.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn silence_and_unsupported_formats() {
        let silence = synthesize_audio(request(0, SyntheticAudioContent::Silence)).expect("synth");
        let layout = crate::pcm16_layout("wav", &silence.data, None, None, true, false)
            .expect("parse")
            .expect("layout");
        assert_eq!(layout.frame_count, 3200);

        let mut unsupported = request(0, SyntheticAudioContent::Sine);
        unsupported.format = AudioFormat::Ogg;
        assert!(matches!(
            synthesize_audio(unsupported),
            Err(AudioError::UnsupportedSynthesis("ogg"))
        ));
    }
}
