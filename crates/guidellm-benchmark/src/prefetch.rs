//! Resolve a profile `min_prefetch` choice to the integer the feed waits on.
//!
//! `start` stays unset so the wait is still the greatest of the single worker,
//! the strategy concurrency cap, and the time-zero trace count. `scheduled`
//! uses a max-request count when one is set, and otherwise the duration
//! window. An explicit number replaces that formula.

use guidellm_config::MinPrefetch;

/// Worker term in the automatic formula. This port runs one process.
const WORKER_FLOOR: i64 = 1;

/// Scheduler prefetch, trace-window count, and known schedule length.
///
/// `explicit` is `None` when the formula should run. `schedule_length` is
/// `None` when the source is not one trace dataset.
#[derive(Debug)]
pub struct ResolvedPrefetch {
    pub explicit: Option<i64>,
    pub trace_count: usize,
    pub schedule_length: Option<usize>,
}

/// Scheduled-offset horizon for a strategy, in seconds.
///
/// Replay divides the duration by `time_scale`. Other strategies use the
/// duration as given. A missing or non-positive duration is no horizon.
pub fn prefetch_horizon(max_duration: Option<f64>, replay_time_scale: Option<f64>) -> Option<f64> {
    let horizon = max_duration.filter(|seconds| *seconds > 0.0)?;
    match replay_time_scale {
        Some(scale) if scale > 0.0 => Some(horizon / scale),
        _ => Some(horizon),
    }
}

/// Turn a profile choice into the values the feed wait uses.
///
/// `offsets` is the sample-trimmed schedule for a single trace, in emission
/// order. `single_trace` is false for synthetic text and tables.
///
/// # Errors
///
/// Explicit `scheduled` with neither a request count nor a duration, or
/// `scheduled` without a request count on a source that is not one trace.
pub fn resolve_profile_prefetch(
    mode: MinPrefetch,
    single_trace: bool,
    offsets: &[f64],
    horizon: Option<f64>,
    max_requests: Option<u64>,
) -> Result<ResolvedPrefetch, String> {
    if let MinPrefetch::Count(count) = mode {
        return Ok(ResolvedPrefetch {
            explicit: Some(count),
            trace_count: 0,
            schedule_length: single_trace.then_some(offsets.len()),
        });
    }
    let request_count = max_requests.filter(|count| *count > 0);
    // Explicit start ignores a request cap. Omit uses scheduled when either
    // cap can name what this run will send.
    let selected = match mode {
        MinPrefetch::Auto if request_count.is_some() || horizon.is_some() => MinPrefetch::Scheduled,
        MinPrefetch::Auto => MinPrefetch::Start,
        other => other,
    };
    if selected == MinPrefetch::Scheduled {
        if let Some(count) = request_count {
            // The count is explicit so the worker and concurrency floor do not raise it.
            return Ok(ResolvedPrefetch {
                explicit: Some(i64::try_from(count).unwrap_or(i64::MAX)),
                trace_count: 0,
                schedule_length: single_trace.then_some(offsets.len()),
            });
        }
        if horizon.is_none() {
            return Err(
                "min_prefetch=scheduled needs a max_requests, min_requests, or max_duration \
                 constraint. Use min_prefetch=start or a conversation count instead."
                    .into(),
            );
        }
    }
    let window = if selected == MinPrefetch::Scheduled {
        horizon
    } else {
        None
    };
    if !single_trace {
        if mode == MinPrefetch::Scheduled {
            return Err("min_prefetch=scheduled applies to a single trace dataset \
                 when max_requests or min_requests is not set."
                .into());
        }
        // start and omit have no schedule. The formula uses workers and concurrency.
        return Ok(ResolvedPrefetch {
            explicit: None,
            trace_count: 0,
            schedule_length: None,
        });
    }
    let limit = window.unwrap_or(0.0);
    let trace_count = offsets.iter().filter(|offset| **offset <= limit).count();
    Ok(ResolvedPrefetch {
        explicit: None,
        trace_count,
        schedule_length: Some(offsets.len()),
    })
}

/// Apply the automatic formula, or pass an explicit count through.
///
/// `requests_limit` is the strategy concurrency cap. `None` contributes 0,
/// not a global ceiling.
pub fn resolve_min_prefetch(
    explicit: Option<i64>,
    requests_limit: Option<u64>,
    trace_count: usize,
) -> i64 {
    if let Some(count) = explicit {
        return count;
    }
    let concurrency = i64::try_from(requests_limit.unwrap_or(0)).unwrap_or(i64::MAX);
    WORKER_FLOOR.max(concurrency).max(trace_count as i64)
}

/// "Out of" count for the load line. `-1` uses the known schedule length.
pub fn prefetch_progress_target(resolved: i64, schedule_length: Option<usize>) -> Option<usize> {
    if resolved > 0 {
        return Some(usize::try_from(resolved).unwrap_or(usize::MAX));
    }
    if resolved < 0 {
        return schedule_length;
    }
    None
}

/// Raise when `-1` waits on a source that never ends.
///
/// # Errors
///
/// The source is indefinite and the explicit count is `-1`.
pub fn reject_full_prefetch(explicit: Option<i64>, indefinite: bool) -> Result<(), String> {
    if explicit.is_some_and(|count| count < 0) && indefinite {
        return Err(
            "min_prefetch=-1 preloads the entire dataset, but this data source \
             does not end. Set profile min_prefetch to a positive count, or set \
             samples to a positive cap."
                .into(),
        );
    }
    Ok(())
}

/// Keep the first `samples` offsets. `None` keeps the whole schedule.
pub fn trim_offsets(offsets: &[f64], samples: Option<usize>) -> &[f64] {
    match samples {
        Some(limit) => {
            let end = limit.min(offsets.len());
            &offsets[..end]
        }
        None => offsets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// start counts time zero. scheduled with only a duration counts the window.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn prefetch_modes_select_the_trace_window() {
        let offsets = [0.0, 0.0, 5.0, 0.0];
        let trimmed = trim_offsets(&offsets, Some(3));
        let start =
            resolve_profile_prefetch(MinPrefetch::Start, true, trimmed, Some(60.0), Some(8))
                .expect("start");
        assert_eq!(start.explicit, None);
        assert_eq!(start.trace_count, 2);
        assert_eq!(start.schedule_length, Some(3));

        let window =
            resolve_profile_prefetch(MinPrefetch::Scheduled, true, trimmed, Some(60.0), None)
                .expect("scheduled");
        assert_eq!(window.explicit, None);
        assert_eq!(window.trace_count, 3);
        assert_eq!(window.schedule_length, Some(3));

        let count =
            resolve_profile_prefetch(MinPrefetch::Count(400), true, trimmed, Some(60.0), Some(8))
                .expect("count");
        assert_eq!(count.explicit, Some(400));
        assert_eq!(count.trace_count, 0);
        assert_eq!(count.schedule_length, Some(3));

        let err = resolve_profile_prefetch(MinPrefetch::Scheduled, true, trimmed, None, None)
            .expect_err("constraint");
        assert!(err.contains("max_requests"));
    }

    /// A max_requests cap is the preload target and is not raised by the formula.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn scheduled_uses_the_request_cap_for_trace_and_synthetic() {
        let offsets = [0.0, 5.0];
        let trace =
            resolve_profile_prefetch(MinPrefetch::Scheduled, true, &offsets, Some(60.0), Some(2))
                .expect("trace");
        assert_eq!(trace.explicit, Some(2));
        assert_eq!(resolve_min_prefetch(trace.explicit, Some(100), 9), 2);

        let synthetic =
            resolve_profile_prefetch(MinPrefetch::Scheduled, false, &[], None, Some(1000))
                .expect("synthetic");
        assert_eq!(synthetic.explicit, Some(1000));
        assert_eq!(synthetic.schedule_length, None);

        let omitted =
            resolve_profile_prefetch(MinPrefetch::Auto, false, &[], None, Some(4)).expect("omit");
        assert_eq!(omitted.explicit, Some(4));

        let omitted_window =
            resolve_profile_prefetch(MinPrefetch::Auto, true, &offsets, Some(60.0), None)
                .expect("window");
        assert_eq!(omitted_window.explicit, None);
        assert_eq!(omitted_window.trace_count, 2);

        let omitted_start =
            resolve_profile_prefetch(MinPrefetch::Auto, false, &[], None, None).expect("start");
        assert_eq!(omitted_start.explicit, None);
        assert_eq!(omitted_start.trace_count, 0);
    }

    /// start on a non-trace source matches omit. scheduled without a request cap requires a trace.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn start_on_synthetic_waits_for_workers_and_concurrency() {
        let start =
            resolve_profile_prefetch(MinPrefetch::Start, false, &[], None, Some(8)).expect("start");
        assert_eq!(start.explicit, None);
        assert_eq!(start.trace_count, 0);
        assert_eq!(start.schedule_length, None);
        let omitted =
            resolve_profile_prefetch(MinPrefetch::Auto, false, &[], None, None).expect("omit");
        assert_eq!(omitted.explicit, None);
        assert_eq!(omitted.trace_count, 0);
        let omitted_window =
            resolve_profile_prefetch(MinPrefetch::Auto, false, &[], Some(60.0), None)
                .expect("omit");
        assert_eq!(omitted_window.schedule_length, None);
        let err = resolve_profile_prefetch(MinPrefetch::Scheduled, false, &[], Some(60.0), None)
            .expect_err("trace");
        assert!(err.contains("trace dataset"));
    }

    /// Replay scales the duration. Other strategies use it as given.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn horizon_follows_duration_and_replay_scale() {
        assert_eq!(prefetch_horizon(Some(60.0), Some(2.0)), Some(30.0));
        assert_eq!(prefetch_horizon(Some(60.0), None), Some(60.0));
        assert_eq!(prefetch_horizon(None, Some(2.0)), None);
        assert_eq!(prefetch_horizon(Some(0.0), Some(2.0)), None);
    }

    /// An explicit count replaces the formula. Automatic uses the greatest demand.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn automatic_prefetch_uses_the_greatest_demand() {
        assert_eq!(resolve_min_prefetch(None, None, 400), 400);
        assert_eq!(resolve_min_prefetch(None, Some(8), 0), 8);
        assert_eq!(resolve_min_prefetch(None, None, 0), 1);
        assert_eq!(resolve_min_prefetch(Some(3), None, 400), 3);
        assert_eq!(resolve_min_prefetch(Some(0), Some(8), 400), 0);
        assert_eq!(resolve_min_prefetch(Some(-1), None, 400), -1);
    }

    /// The load line uses the resolved need, or the trace length for a full wait.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn progress_target_is_the_required_count() {
        assert_eq!(prefetch_progress_target(400, Some(900)), Some(400));
        assert_eq!(prefetch_progress_target(-1, Some(900)), Some(900));
        assert_eq!(prefetch_progress_target(-1, None), None);
        assert_eq!(prefetch_progress_target(0, Some(900)), None);
    }

    /// `-1` is rejected only for a source that never ends.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn full_prefetch_rejects_an_indefinite_source() {
        assert!(reject_full_prefetch(Some(-1), true).is_err());
        assert!(reject_full_prefetch(Some(-1), false).is_ok());
        assert!(reject_full_prefetch(None, true).is_ok());
        assert!(reject_full_prefetch(Some(4), true).is_ok());
    }
}
