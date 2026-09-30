use std::time::Duration;

use rand_distr::{Distribution, Normal};

use crate::config::MockServerConfig;

/// How generation sleeps are scheduled. Zero delay skips the timer entirely.
#[derive(Debug, Clone, Copy)]
pub(crate) enum DelayMode {
    Zero,
    Fixed { ttft: Duration, itl: Duration },
    Jitter,
}

impl DelayMode {
    pub(crate) fn from_config(config: &MockServerConfig) -> Self {
        if config.ttft_ms == 0.0
            && config.ttft_ms_std == 0.0
            && config.itl_ms == 0.0
            && config.itl_ms_std == 0.0
        {
            return DelayMode::Zero;
        }
        if config.ttft_ms_std == 0.0 && config.itl_ms_std == 0.0 {
            return DelayMode::Fixed {
                ttft: ms(config.ttft_ms),
                itl: ms(config.itl_ms),
            };
        }
        DelayMode::Jitter
    }
}

fn ms(value: f64) -> Duration {
    Duration::from_secs_f64((value.max(0.0)) / 1000.0)
}

/// Normal draw clamped at 0. A standard deviation of 0 returns `mean`.
pub(crate) fn sample_number(mean: f64, std: f64) -> f64 {
    if std == 0.0 || !std.is_finite() {
        return mean.max(0.0);
    }
    match Normal::new(mean, std) {
        Ok(dist) => dist.sample(&mut rand::thread_rng()).max(0.0),
        Err(_) => mean.max(0.0),
    }
}

/// `min(int(sample(output_tokens)), cap)` matching the Python mock server.
pub(crate) fn completion_tokens(config: &MockServerConfig, cap: Option<u64>) -> u64 {
    let sampled = sample_number(config.output_tokens as f64, config.output_tokens_std);
    let mut n = sampled as u64;
    if let Some(cap) = cap {
        n = n.min(cap);
    }
    n
}

pub(crate) fn sample_ttft(config: &MockServerConfig) -> Duration {
    ms(sample_number(config.ttft_ms, config.ttft_ms_std))
}

pub(crate) fn sample_itl(config: &MockServerConfig) -> Duration {
    ms(sample_number(config.itl_ms, config.itl_ms_std))
}

/// One sleep for a non-streaming response: TTFT plus every inter-token gap.
pub(crate) fn nonstream_delay(config: &MockServerConfig, mode: DelayMode, tokens: u64) -> Duration {
    let gaps = tokens.saturating_sub(1);
    match mode {
        DelayMode::Zero => Duration::ZERO,
        DelayMode::Fixed { ttft, itl } => ttft + itl.saturating_mul(gaps as u32),
        DelayMode::Jitter => {
            let mut total = sample_ttft(config);
            for _ in 0..gaps {
                total += sample_itl(config);
            }
            total
        }
    }
}
