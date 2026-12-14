//! Pure-Rust audio primitives shared by data generation, the backend finalizer,
//! and the mock server.
//!
//! Nothing in this crate is meant to run inside a streaming request loop except
//! the tiny, allocation-free helpers explicitly documented as cheap.

mod codec;
mod continuity;
mod error;
mod format;
mod synth;

pub use codec::{decode_with_metadata, encode_pcm16, DecodedAudio};
pub use continuity::{
    compute_audio_continuity, AudioContinuity, DEFAULT_AUDIO_UNDERRUN_THRESHOLD_SEC,
};
pub use error::AudioError;
pub use format::{
    encode_pcm16_wav, pcm16_layout, wrap_pcm16_in_wav, Pcm16Layout, PCM16_BYTES_PER_SAMPLE,
    PCM_WAV_HEADER_SIZE,
};
pub use synth::{synthesize_audio, SyntheticAudioRequest};
