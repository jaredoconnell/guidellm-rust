//! OpenAI-compatible mock server aimed at saturating GuideLLM clients.
//!
//! Token text is a repeated `x`. Frames are built once and either written in
//! one buffer (zero delay) or paced with TTFT / inter-token sleeps.

mod body;
mod config;
mod scan;
mod server;
mod timing;

pub use config::MockServerConfig;
pub use server::{serve, serve_listener};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum MockError {
    #[error("invalid mock server config: {0}")]
    Config(String),
    #[error("failed to bind mock server: {0}")]
    Bind(String),
    #[error("tokenizer: {0}")]
    Tokenizer(#[from] guidellm_tokenizer::TokenizerError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}
