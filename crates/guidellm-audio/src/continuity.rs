//! Realtime playback-buffer simulation for streamed audio continuity.

pub const DEFAULT_AUDIO_UNDERRUN_THRESHOLD_SEC: f64 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioContinuity {
    pub max_underrun_seconds: f64,
    pub underrun_event_count: u64,
    pub is_continuous: bool,
}

impl AudioContinuity {
    pub const TRIVIALLY_CONTINUOUS: Self = Self {
        max_underrun_seconds: 0.0,
        underrun_event_count: 0,
        is_continuous: true,
    };
}

/// Simulate a PCM player consuming at realtime against chunk arrivals.
///
/// A deficit greater than `threshold_s` is an audible gap. Fewer than two
/// chunks (or mismatched inputs) is trivially continuous, matching upstream.
pub fn compute_audio_continuity(
    chunk_arrival_times_s: &[f64],
    chunk_bytes: &[usize],
    sample_rate: u32,
    sample_width: usize,
    channels: u32,
    threshold_s: f64,
) -> AudioContinuity {
    let n = chunk_arrival_times_s.len();
    if n < 2 || n != chunk_bytes.len() {
        return AudioContinuity::TRIVIALLY_CONTINUOUS;
    }
    let bytes_per_second = sample_rate as f64 * sample_width as f64 * channels as f64;
    if bytes_per_second <= 0.0 {
        return AudioContinuity::TRIVIALLY_CONTINUOUS;
    }

    // `buffer_empty_at_s` is when the consumer would exhaust everything
    // received so far. If the next chunk arrives later, the player starved;
    // record the gap, count one underrun, and restart the buffer at arrival.
    let mut buffer_empty_at_s = chunk_arrival_times_s[0] + chunk_bytes[0] as f64 / bytes_per_second;
    let mut max_underrun_s: f64 = 0.0;
    let mut event_count: u64 = 0;

    for (arrival, bytes) in chunk_arrival_times_s[1..]
        .iter()
        .zip(chunk_bytes[1..].iter())
    {
        if *arrival > buffer_empty_at_s {
            max_underrun_s = max_underrun_s.max(*arrival - buffer_empty_at_s);
            event_count += 1;
            buffer_empty_at_s = *arrival;
        }
        buffer_empty_at_s += *bytes as f64 / bytes_per_second;
    }

    // The clip is continuous when no single underrun exceeds the threshold.
    AudioContinuity {
        max_underrun_seconds: max_underrun_s,
        underrun_event_count: event_count,
        is_continuous: max_underrun_s <= threshold_s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Playback deficit matches the upstream buffer simulation.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn detects_realtime_underrun() {
        let stats = compute_audio_continuity(&[0.0, 0.3], &[1600, 1600], 16_000, 2, 1, 0.1);
        assert!((stats.max_underrun_seconds - 0.25).abs() < 1e-9);
        assert_eq!(stats.underrun_event_count, 1);
        assert!(!stats.is_continuous);
    }

    /// Fewer than two chunks or mismatched lengths is trivially continuous.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn short_or_mismatched_input_is_continuous() {
        assert_eq!(
            compute_audio_continuity(&[0.0], &[100], 16_000, 2, 1, 0.1),
            AudioContinuity::TRIVIALLY_CONTINUOUS
        );
        assert_eq!(
            compute_audio_continuity(&[0.0, 0.1], &[100], 16_000, 2, 1, 0.1),
            AudioContinuity::TRIVIALLY_CONTINUOUS
        );
    }

    /// A stream that stays ahead of the player has no underrun.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn buffered_stream_is_continuous() {
        let stats =
            compute_audio_continuity(&[0.0, 0.03, 0.04], &[1600, 1600, 1600], 16_000, 2, 1, 0.1);
        assert_eq!(stats.max_underrun_seconds, 0.0);
        assert_eq!(stats.underrun_event_count, 0);
        assert!(stats.is_continuous);
    }
}
