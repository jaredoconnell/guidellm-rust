//! Dataset load phase reporting for benchmarks (live bar + shared throttling).

use std::time::{Duration, Instant};

/// Update the benchmark overall progress message during long dataset loads.
pub trait LoadStatus {
    fn set_message(&mut self, message: &str);
}

/// Push a short status line to the live UI when a reporter is wired.
pub fn report_load_status(status: &mut Option<&mut dyn LoadStatus>, message: impl AsRef<str>) {
    if let Some(reporter) = status.as_deref_mut() {
        reporter.set_message(message.as_ref());
    }
}

const PERIODIC_LOG_INTERVAL: Duration = Duration::from_secs(5);

/// Time-based progress logs (always) plus row milestones for large workloads.
pub fn should_log_periodic_progress(
    processed: usize,
    total: usize,
    last_log: Instant,
    now: Instant,
    row_interval: usize,
    large_total_threshold: usize,
) -> bool {
    if processed == 0 && total == 0 {
        return false;
    }
    if now.duration_since(last_log) >= PERIODIC_LOG_INTERVAL {
        return true;
    }
    if total > large_total_threshold
        && processed > 0
        && row_interval > 0
        && processed.is_multiple_of(row_interval)
    {
        return true;
    }
    false
}
