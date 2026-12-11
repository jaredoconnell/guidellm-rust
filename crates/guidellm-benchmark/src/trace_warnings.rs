//! Post-run checks that a trace replay kept the trace's arrival schedule.

use guidellm_schemas::{BenchmarkRequests, BenchmarkWarning, WarningOperator, WarningUnit};

const LATE_TOLERANCE_SEC: f64 = 0.1;

/// One conversation root as recorded on its completed request.
#[derive(Debug, Clone, Copy)]
pub struct RootQueue {
    pub relative_timestamp: f64,
    pub queued: f64,
    /// The root request failed. It is left out of the shortfall census.
    pub errored: bool,
}

/// Roots from the compiled request lists, in no particular order.
///
/// A root has no parents. `queued` is the loader accept time. A conversation
/// the loader never accepted has no entry here.
pub fn replay_root_queues(requests: &BenchmarkRequests) -> Vec<RootQueue> {
    let mut roots = Vec::new();
    push_roots(&mut roots, &requests.successful, false);
    push_roots(&mut roots, &requests.incomplete, false);
    push_roots(&mut roots, &requests.errored, true);
    roots
}

fn push_roots(
    roots: &mut Vec<RootQueue>,
    stats: &[guidellm_schemas::GenerativeRequestStats],
    errored: bool,
) {
    roots.extend(
        stats
            .iter()
            .filter(|stats| stats.info.parent_node_ids.is_empty())
            .filter_map(|stats| {
                Some(RootQueue {
                    relative_timestamp: stats.info.settings.relative_timestamp.unwrap_or(0.0),
                    queued: stats.info.timings.queued?,
                    errored,
                })
            }),
    );
}

/// Compare a replay schedule with the conversations the loader queued.
///
/// A conversation is due when its scheduled start is at or before queuing
/// stopped. A root counts as sent when its `queued` time is at or before
/// that stop. `samples` greater than zero keeps only the first that many
/// offsets. An empty result means the replay kept its schedule.
///
/// Errored roots are removed from the due offsets and from the sent count.
/// A shortfall among the conversations that did not error still warns.
///
/// Note that these warnings are added on separately from the schema-defined warnings.
pub fn trace_replay_warnings(
    time_scale: f64,
    start_time: f64,
    end_queuing_time: Option<f64>,
    start_offsets: &[f64],
    roots: &[RootQueue],
    samples: i64,
) -> Vec<BenchmarkWarning> {
    let offsets = if samples > 0 {
        let n = samples as usize;
        &start_offsets[..n.min(start_offsets.len())]
    } else {
        start_offsets
    };
    let due = due_offsets(offsets, start_time, end_queuing_time, time_scale);
    let due = without_errored_roots(&due, roots);
    let sent = roots
        .iter()
        .filter(|root| !root.errored)
        .filter(|root| match end_queuing_time {
            Some(end) => root.queued <= end,
            None => true,
        })
        .count();
    let mut warnings = Vec::new();
    let left_out = due.len().saturating_sub(sent);
    if left_out > 0 {
        let sent = due.len() - left_out;
        warnings.push(BenchmarkWarning {
            code: "trace_replay_shortfall".into(),
            message: format!(
                "Trace replay sent {sent} of {due} conversations due by the time queuing stopped. Prompt generation fell behind; cap max_context_len for large traces.",
                due = due.len()
            ),
            observed: left_out as f64,
            operator: WarningOperator::Gt,
            target: 0.0,
            unit: WarningUnit::Count,
            sample_count: due.len() as u64,
            note: String::new(),
        });
    }
    let late = late_delays(start_time, time_scale, roots);
    if !late.is_empty() {
        let max_late = late.iter().copied().fold(0.0_f64, f64::max);
        warnings.push(BenchmarkWarning {
            code: "trace_replay_late_queue".into(),
            message: format!(
                "Trace replay queued {} conversations after their scheduled start (max {max_late:.1}s). The arrival pattern no longer matches the trace. Consider setting or increasing profile min_prefetch.",
                late.len()
            ),
            observed: max_late,
            operator: WarningOperator::Gt,
            target: LATE_TOLERANCE_SEC,
            unit: WarningUnit::Seconds,
            sample_count: late.len() as u64,
            note: String::new(),
        });
    }
    warnings
}

fn due_offsets(
    offsets: &[f64],
    start_time: f64,
    end_queuing_time: Option<f64>,
    time_scale: f64,
) -> Vec<f64> {
    let Some(end) = end_queuing_time else {
        return offsets.to_vec();
    };
    let scale = if time_scale == 0.0 { 1.0 } else { time_scale };
    let limit = (end - start_time) / scale;
    offsets
        .iter()
        .copied()
        .filter(|offset| *offset <= limit)
        .collect()
}

/// Drop one due offset for each errored root with that start time.
fn without_errored_roots(due: &[f64], roots: &[RootQueue]) -> Vec<f64> {
    let mut due = due.to_vec();
    for root in roots.iter().filter(|root| root.errored) {
        let Some(index) = due
            .iter()
            .position(|offset| (offset - root.relative_timestamp).abs() <= 1e-6)
        else {
            continue;
        };
        due.remove(index);
    }
    due
}

fn late_delays(start_time: f64, time_scale: f64, roots: &[RootQueue]) -> Vec<f64> {
    roots
        .iter()
        .filter_map(|root| {
            let expected = start_time + time_scale * root.relative_timestamp;
            let delay = root.queued - expected;
            (delay > LATE_TOLERANCE_SEC).then_some(delay)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(offset: f64, queued: f64) -> RootQueue {
        RootQueue {
            relative_timestamp: offset,
            queued,
            errored: false,
        }
    }

    fn errored_root(offset: f64, queued: f64) -> RootQueue {
        RootQueue {
            relative_timestamp: offset,
            queued,
            errored: true,
        }
    }

    /// A shortfall names how many due conversations were never queued.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn shortfall_warns_that_prompt_generation_fell_behind() {
        let warnings = trace_replay_warnings(
            1.0,
            100.0,
            Some(160.0),
            &[0.0, 10.0, 70.0],
            &[root(0.0, 100.0)],
            -1,
        );
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].message.contains("sent 1 of 2"));
        assert!(warnings[0].message.contains("fell behind"));
    }

    /// Queuing after the scheduled start, past the jitter tolerance, warns.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn late_enqueue_warns() {
        let warnings = trace_replay_warnings(
            1.0,
            100.0,
            Some(160.0),
            &[0.0, 10.0],
            &[root(0.0, 100.0), root(10.0, 118.3)],
            -1,
        );
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].message.contains("queued 1 conversations"));
        assert!(warnings[0].message.contains("max 8.3s"));
    }

    /// A loader stamp from before the clock is on time even if the scheduler
    /// takes the graph later.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn queued_before_the_clock_is_not_late() {
        let warnings = trace_replay_warnings(
            1.0,
            100.0,
            Some(160.0),
            &[0.0, 10.0],
            &[root(0.0, 90.0), root(10.0, 95.0)],
            -1,
        );
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    /// On-time enqueue of every due conversation produces no warning.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn on_time_replay_is_quiet() {
        let warnings = trace_replay_warnings(
            1.0,
            100.0,
            Some(160.0),
            &[0.0, 10.0, 80.0],
            &[root(0.0, 100.0), root(10.0, 110.05)],
            -1,
        );
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    /// An errored conversation is left out of the census. Another missing one still warns.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn errored_roots_are_excluded_and_other_shortfalls_remain() {
        let warnings = trace_replay_warnings(
            1.0,
            100.0,
            Some(160.0),
            &[0.0, 10.0, 20.0],
            &[root(0.0, 100.0), errored_root(10.0, 110.0)],
            -1,
        );
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].message.contains("sent 1 of 2"), "{warnings:?}");
        assert!(warnings[0].message.contains("fell behind"));
    }

    /// When every missing due conversation errored, the shortfall stays quiet.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn shortfall_is_quiet_when_the_gap_is_only_errors() {
        let warnings = trace_replay_warnings(
            1.0,
            100.0,
            Some(160.0),
            &[0.0, 10.0, 70.0],
            &[root(0.0, 100.0), errored_root(10.0, 110.0)],
            -1,
        );
        assert!(warnings.is_empty(), "{warnings:?}");
    }
}
