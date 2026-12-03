//! Warmup and cooldown measurement windows.
//!
//! A phase is a slice of the run, not idle time before or after it. Reported
//! request metrics include requests that overlap `[measure_start, measure_end]`.
//! Token events are included only when that event's own interval overlaps the
//! same window (GuideLLM #1079).

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// How `percent` and `value` map onto a duration or a request count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TransientPhaseMode {
    Duration,
    Requests,
    #[default]
    PreferDuration,
    PreferRequests,
    Both,
}

/// Warmup or cooldown size. A bare number below 1 is a fraction; 1 or more is
/// an absolute duration in seconds or a request count, depending on `mode`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransientPhaseConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub percent: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default)]
    pub mode: TransientPhaseMode,
}

impl Default for TransientPhaseConfig {
    fn default() -> Self {
        Self {
            percent: None,
            value: None,
            mode: TransientPhaseMode::PreferDuration,
        }
    }
}

impl TransientPhaseConfig {
    /// Python `TransientPhaseConfig.create_from_value` for a number.
    pub fn from_number(value: f64) -> Self {
        if value < 1.0 {
            Self {
                percent: Some(value),
                value: None,
                ..Self::default()
            }
        } else {
            Self {
                percent: None,
                value: Some(value),
                ..Self::default()
            }
        }
    }

    /// Whether this phase actually trims anything (vs. the inactive default).
    pub fn is_active(&self) -> bool {
        self.percent.is_some() || self.value.is_some()
    }

    /// Accept null, a number, a numeric string, or a phase object.
    pub fn from_json_value(value: &Value) -> Result<Self, String> {
        match value {
            Value::Null => Ok(Self::default()),
            Value::Number(n) => n
                .as_f64()
                .map(Self::from_number)
                .ok_or_else(|| "phase value must be a finite number".into()),
            Value::String(s) => s
                .parse::<f64>()
                .map(Self::from_number)
                .map_err(|_| format!("invalid phase number {s}")),
            Value::Object(_) => serde_json::from_value(value.clone()).map_err(|e| e.to_string()),
            _ => Err("phase must be a number or object".into()),
        }
    }

    /// `(duration_seconds, request_count)`.
    ///
    /// A duration is produced only when `max_seconds` is known, and a request
    /// count only when `max_requests` is known. `prefer_duration` drops the
    /// request limit when a duration is available, and the reverse for
    /// `prefer_requests`.
    pub fn compute_limits(
        &self,
        max_requests: Option<u64>,
        max_seconds: Option<f64>,
    ) -> (Option<f64>, Option<u64>) {
        let mut duration = None;
        let mut requests = None;

        if self.mode != TransientPhaseMode::Requests {
            if let Some(max_seconds) = max_seconds {
                duration = match self.percent {
                    Some(percent) => Some(percent * max_seconds),
                    None => self.value,
                };
            }
        }
        if self.mode != TransientPhaseMode::Duration {
            if let Some(max_requests) = max_requests {
                requests = match self.percent {
                    Some(percent) => Some((percent * max_requests as f64) as u64),
                    None => self.value.map(|v| v as u64),
                };
            }
        }
        if matches!(self.mode, TransientPhaseMode::PreferDuration) && duration.is_some() {
            requests = None;
        } else if matches!(self.mode, TransientPhaseMode::PreferRequests) && requests.is_some() {
            duration = None;
        }
        (duration, requests)
    }
}

/// One terminal request, in completion order when collected that way.
#[derive(Debug, Clone, Copy)]
pub struct RequestSpan {
    pub start: Option<f64>,
    pub end: Option<f64>,
}

/// Timestamps written onto scheduler metrics and used to filter the report.
#[derive(Debug, Clone, Copy)]
pub struct MeasurementWindow {
    pub request_start: f64,
    pub request_end: f64,
    pub measure_start: f64,
    pub measure_end: f64,
}

impl MeasurementWindow {
    pub fn warmup_duration(self) -> f64 {
        (self.measure_start - self.request_start).max(0.0)
    }

    pub fn cooldown_duration(self) -> f64 {
        (self.request_end - self.measure_end).max(0.0)
    }

    pub fn run_duration(self) -> f64 {
        (self.request_end - self.request_start).max(0.0)
    }

    pub fn measure_duration(self) -> f64 {
        (self.measure_end - self.measure_start).max(0.0)
    }

    /// Window covering every span. Used when no warmup or cooldown is configured.
    pub fn enclosing(run_start: f64, spans: &[RequestSpan]) -> Self {
        resolve_measurement_window(
            run_start,
            &TransientPhaseConfig::default(),
            &TransientPhaseConfig::default(),
            None,
            None,
            spans,
        )
    }
}

/// Open overlap: the event ends at or after the window starts and starts at or
/// before the window ends. A missing start is an instantaneous event at `end`.
pub fn event_overlaps(
    start: Option<f64>,
    end: Option<f64>,
    window_start: f64,
    window_end: f64,
) -> bool {
    let Some(end) = end else {
        return false;
    };
    let start = start.unwrap_or(end);
    end >= window_start && start <= window_end
}

/// Resolve measure bounds from phase config and completed spans.
///
/// `spans` must be in completion order. Duration warmup is `run_start + phase`.
/// Request-count warmup ends at the start of the request that crosses the count.
/// Cooldown duration is `run_start + max_seconds - phase` when a duration budget
/// exists. If a limit is configured but never reached, that side falls back to
/// the first request start or the last request end.
pub fn resolve_measurement_window(
    run_start: f64,
    warmup: &TransientPhaseConfig,
    cooldown: &TransientPhaseConfig,
    max_requests: Option<u64>,
    max_seconds: Option<f64>,
    spans: &[RequestSpan],
) -> MeasurementWindow {
    let request_start = spans
        .iter()
        .filter_map(|span| span.start)
        .reduce(f64::min)
        .unwrap_or(run_start);
    let request_end = spans
        .iter()
        .filter_map(|span| span.end)
        .reduce(f64::max)
        .unwrap_or(request_start);

    let (warm_dur, warm_reqs) = warmup.compute_limits(max_requests, max_seconds);
    let (cool_dur, cool_reqs) = cooldown.compute_limits(max_requests, max_seconds);

    let measure_start = if warm_dur.is_none() && warm_reqs.is_none() {
        request_start
    } else {
        let duration_at = warm_dur.map(|secs| run_start + secs);
        let (request_at, request_pending) = request_transition_start(warm_reqs, spans);
        combine_transition(duration_at, request_at, request_pending, true).unwrap_or(request_start)
    };

    let measure_end = if cool_dur.is_none() && cool_reqs.is_none() {
        request_end
    } else {
        let duration_at = match cool_dur {
            Some(secs) => max_seconds.map(|total| run_start + total - secs),
            None => None,
        };
        let duration_pending = cool_dur.is_some() && max_seconds.is_none();
        let (request_at, request_pending) = request_transition_end(cool_reqs, max_requests, spans);
        combine_transition(
            duration_at,
            request_at,
            duration_pending || request_pending,
            false,
        )
        .unwrap_or(request_end)
    };

    MeasurementWindow {
        request_start,
        request_end,
        measure_start,
        measure_end,
    }
}

/// Start time of the request that makes `processed == phase_requests + 1`.
fn request_transition_start(
    phase_requests: Option<u64>,
    spans: &[RequestSpan],
) -> (Option<f64>, bool) {
    let Some(n) = phase_requests else {
        return (None, false);
    };
    if spans.len() as u64 > n {
        let span = &spans[n as usize];
        (span.start.or(span.end), false)
    } else {
        (None, true)
    }
}

/// Completion time of the request after which `remaining == phase_requests`.
fn request_transition_end(
    phase_requests: Option<u64>,
    max_requests: Option<u64>,
    spans: &[RequestSpan],
) -> (Option<f64>, bool) {
    let Some(n) = phase_requests else {
        return (None, false);
    };
    let Some(total) = max_requests else {
        return (None, true);
    };
    // Python fires when `remaining_requests == phase_requests` on a terminal
    // update, i.e. once `total - processed == n`.
    let processed = total.saturating_sub(n);
    if processed >= 1 && spans.len() as u64 >= processed {
        (spans[(processed - 1) as usize].end, false)
    } else {
        (None, true)
    }
}

/// `start` uses max of the two bounds; `end` uses min. A pending bound blocks
/// the transition until finalize, matching Python's `-1` sentinel.
fn combine_transition(
    duration_at: Option<f64>,
    request_at: Option<f64>,
    pending: bool,
    at_start: bool,
) -> Option<f64> {
    if pending {
        return None;
    }
    match (duration_at, request_at) {
        (Some(duration), Some(request)) => Some(if at_start {
            duration.max(request)
        } else {
            duration.min(request)
        }),
        (Some(only), None) | (None, Some(only)) => Some(only),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A number at least 1 is seconds; a number below 1 is a fraction.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn number_coercion_seconds_and_percent() {
        let seconds = TransientPhaseConfig::from_number(75.0);
        assert_eq!(seconds.value, Some(75.0));
        assert_eq!(seconds.percent, None);
        let (duration, requests) = seconds.compute_limits(Some(100), Some(275.0));
        assert_eq!(duration, Some(75.0));
        assert_eq!(requests, None);

        let percent = TransientPhaseConfig::from_number(0.1);
        assert_eq!(percent.percent, Some(0.1));
        assert_eq!(percent.value, None);
        let (duration, _) = percent.compute_limits(None, Some(200.0));
        assert_eq!(duration, Some(20.0));
    }

    /// Request-count cooldown ends after `total - phase` requests complete.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn request_count_cooldown_measures_six_of_ten() {
        let spans: Vec<RequestSpan> = (0..10)
            .map(|index| RequestSpan {
                start: Some(index as f64),
                end: Some(index as f64 + 0.5),
            })
            .collect();
        let window = resolve_measurement_window(
            0.0,
            &TransientPhaseConfig::from_number(2.0),
            &TransientPhaseConfig::from_number(2.0),
            Some(10),
            None,
            &spans,
        );
        assert!((window.measure_start - 2.0).abs() < 1e-9);
        assert!((window.measure_end - 7.5).abs() < 1e-9);
        let measured = spans
            .iter()
            .filter(|span| {
                event_overlaps(
                    span.start,
                    span.end,
                    window.measure_start,
                    window.measure_end,
                )
            })
            .count();
        assert_eq!(measured, 6);
    }

    /// Warmup and cooldown durations are the measured gaps, including zero.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn durations_match_measured_gaps() {
        let idle = MeasurementWindow::enclosing(0.0, &[]);
        assert_eq!(idle.warmup_duration(), 0.0);
        assert_eq!(idle.cooldown_duration(), 0.0);

        let spans = [RequestSpan {
            start: Some(0.0),
            end: Some(275.0),
        }];
        let window = resolve_measurement_window(
            0.0,
            &TransientPhaseConfig::from_number(75.0),
            &TransientPhaseConfig::from_number(25.0),
            None,
            Some(275.0),
            &spans,
        );
        assert!((window.measure_start - 75.0).abs() < 1e-9);
        assert!((window.measure_end - 250.0).abs() < 1e-9);
        assert!((window.warmup_duration() - 75.0).abs() < 1e-9);
        assert!((window.cooldown_duration() - 25.0).abs() < 1e-9);
    }
}
