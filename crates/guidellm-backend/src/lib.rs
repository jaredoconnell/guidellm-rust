//! OpenAI-compatible HTTP backend.

mod formats;
mod mock;
mod openai;
mod traits;

pub use mock::*;
pub use openai::*;
pub use traits::*;
