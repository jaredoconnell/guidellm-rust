//! OpenAI-compatible HTTP backend.

mod audio_finalize;
mod formats;
mod mock;
mod openai;
mod traits;

pub use audio_finalize::finalize_audio;
pub use mock::*;
pub use openai::*;
pub use traits::*;
