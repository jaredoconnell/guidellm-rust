use crate::MockError;

/// CLI and environment settings. Field defaults match the Python mock server.
///
/// `request_latency` and `request_latency_std` are accepted so copied commands
/// work. The Python server never reads them; non-streaming waits for TTFT plus
/// the inter-token sum, and this server does the same.
#[derive(Debug, Clone)]
pub struct MockServerConfig {
    pub host: String,
    pub port: u16,
    pub workers: u16,
    pub model: String,
    pub processor: Option<String>,
    pub request_latency: f64,
    pub request_latency_std: f64,
    pub ttft_ms: f64,
    pub ttft_ms_std: f64,
    pub itl_ms: f64,
    pub itl_ms_std: f64,
    pub output_tokens: u64,
    pub output_tokens_std: f64,
    pub image_tokens: u64,
    pub video_tokens: u64,
    pub audio_tokens_per_second: f64,
    pub fail_after_requests: Option<u64>,
    pub max_concurrent_requests: Option<usize>,
    pub log_request_received: bool,
    /// Set on re-exec'd worker processes so they share the listen port.
    pub reuseport: bool,
}

impl Default for MockServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8000,
            workers: 1,
            model: "llama-3.1-8b-instruct".into(),
            processor: None,
            request_latency: 3.0,
            request_latency_std: 0.0,
            ttft_ms: 150.0,
            ttft_ms_std: 0.0,
            itl_ms: 10.0,
            itl_ms_std: 0.0,
            output_tokens: 128,
            output_tokens_std: 0.0,
            image_tokens: 576,
            video_tokens: 1024,
            audio_tokens_per_second: 25.0,
            fail_after_requests: None,
            max_concurrent_requests: None,
            log_request_received: false,
            reuseport: false,
        }
    }
}

impl MockServerConfig {
    pub(crate) fn validate(&self) -> Result<(), MockError> {
        if self.workers == 0 {
            return Err(MockError::Config("--workers must be at least 1".into()));
        }
        if self.max_concurrent_requests == Some(0) {
            return Err(MockError::Config(
                "--max-concurrent-requests must be at least 1".into(),
            ));
        }
        for (name, value) in [
            ("ttft-ms-std", self.ttft_ms_std),
            ("itl-ms-std", self.itl_ms_std),
            ("output-tokens-std", self.output_tokens_std),
            ("request-latency-std", self.request_latency_std),
        ] {
            if value < 0.0 {
                return Err(MockError::Config(format!("--{name} must be >= 0")));
            }
        }
        if self.audio_tokens_per_second < 0.0 {
            return Err(MockError::Config(
                "--audio-tokens-per-second must be >= 0".into(),
            ));
        }
        Ok(())
    }
}
