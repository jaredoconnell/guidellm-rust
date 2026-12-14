use thiserror::Error;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("[UNUSABLE_BACKEND_RESPONSE] {0}")]
    Unusable(String),
    #[error("unsupported synthetic audio format '{0}' in this port")]
    UnsupportedSynthesis(&'static str),
    #[error("audio codec error: {0}")]
    Codec(String),
    #[error("invalid audio input: {0}")]
    Invalid(String),
}
