//! Scheduler stop constraints (request count, duration, errors, over-saturation).

mod error;
mod saturation;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use guidellm_config::{
    constraint_value_f64, constraint_value_u64, ConstraintArgs, OverSaturationMode, StoppingScope,
};
use guidellm_schemas::RequestInfo;

pub use error::{MaxErrorRateConstraint, MaxErrorsConstraint, MaxGlobalErrorRateConstraint};
pub use saturation::{approx_t_ppf, OverSaturationConstraint};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerAction {
    Continue,
    StopQueuing,
    StopAll,
}

/// Result of evaluating a constraint hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstraintUpdate {
    pub action: SchedulerAction,
    pub stopping_scope: StoppingScope,
    /// Whether the request may still be dispatched.
    ///
    /// Only `on_created` can refuse admission, and only a request-count budget
    /// does so once it is exhausted. Other hooks always admit.
    pub admitted: bool,
}

impl ConstraintUpdate {
    pub fn continue_() -> Self {
        Self {
            action: SchedulerAction::Continue,
            stopping_scope: StoppingScope::Current,
            admitted: true,
        }
    }

    pub fn stop(action: SchedulerAction, stopping_scope: StoppingScope) -> Self {
        Self {
            action,
            stopping_scope,
            admitted: true,
        }
    }

    /// Close queuing and drop the request that failed to reserve a budget slot.
    pub fn reject(stopping_scope: StoppingScope) -> Self {
        Self {
            action: SchedulerAction::StopQueuing,
            stopping_scope,
            admitted: false,
        }
    }
}

/// Context passed when a request node is claimed / started.
#[derive(Debug, Clone, Copy)]
pub struct ConstraintStartCtx {
    /// In-flight requests currently being processed (including this one).
    pub concurrent_requests: u64,
    /// Seconds since the strategy started.
    pub elapsed_secs: f64,
}

pub trait Constraint: Send + Sync {
    fn on_created(&self, ctx: &ConstraintStartCtx) -> ConstraintUpdate;
    fn on_processed(&self, info: &RequestInfo) -> ConstraintUpdate;
    fn evaluate_time(&self) -> ConstraintUpdate;
    /// Final over-saturation detector snapshot, when this constraint is one.
    fn saturation_metadata(&self) -> Option<SaturationSnapshot> {
        None
    }
}

/// Last over-saturation detector reading for a finished strategy.
#[derive(Debug, Clone)]
pub struct SaturationSnapshot {
    pub is_over_saturated: bool,
    pub concurrent_slope: Option<f64>,
    pub concurrent_slope_moe: Option<f64>,
    pub concurrent_n: f64,
    pub ttft_slope: Option<f64>,
    pub ttft_slope_moe: Option<f64>,
    pub ttft_n: f64,
    pub ttft_violations: u64,
}

pub struct MaxRequestsConstraint {
    limit: u64,
    created: AtomicU64,
    processed: AtomicU64,
    stopping_scope: StoppingScope,
}

impl MaxRequestsConstraint {
    pub fn new(limit: u64, stopping_scope: StoppingScope) -> Self {
        Self {
            limit,
            created: AtomicU64::new(0),
            processed: AtomicU64::new(0),
            stopping_scope,
        }
    }
}

impl Constraint for MaxRequestsConstraint {
    // `fetch_update` was renamed to `try_update` in Rust 1.100; the new name is
    // unavailable on our MSRV (1.87), so keep the deprecated spelling.
    #[allow(deprecated)]
    fn on_created(&self, _ctx: &ConstraintStartCtx) -> ConstraintUpdate {
        // Reserve one slot against the shared budget. Only the first `limit`
        // callers are admitted, even when many graph tasks arrive at once; the
        // caller that takes the final slot also closes queuing.
        match self
            .created
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |current| {
                (current < self.limit).then_some(current + 1)
            }) {
            Ok(reserved) if reserved + 1 >= self.limit => {
                ConstraintUpdate::stop(SchedulerAction::StopQueuing, self.stopping_scope)
            }
            Ok(_) => ConstraintUpdate::continue_(),
            Err(_) => ConstraintUpdate::reject(self.stopping_scope),
        }
    }

    fn on_processed(&self, _info: &RequestInfo) -> ConstraintUpdate {
        let n = self.processed.fetch_add(1, Ordering::SeqCst) + 1;
        if n >= self.limit {
            ConstraintUpdate::stop(SchedulerAction::StopAll, self.stopping_scope)
        } else {
            ConstraintUpdate::continue_()
        }
    }

    fn evaluate_time(&self) -> ConstraintUpdate {
        ConstraintUpdate::continue_()
    }
}

/// Stops queuing only after `limit` requests have been processed.
///
/// Creating requests does not close the queue. When the processed count is
/// reached, in-flight work is left running (`StopQueuing`, not `StopAll`).
pub struct MinRequestsConstraint {
    limit: u64,
    processed: AtomicU64,
    stopping_scope: StoppingScope,
}

impl MinRequestsConstraint {
    pub fn new(limit: u64, stopping_scope: StoppingScope) -> Self {
        Self {
            limit,
            processed: AtomicU64::new(0),
            stopping_scope,
        }
    }
}

impl Constraint for MinRequestsConstraint {
    fn on_created(&self, _ctx: &ConstraintStartCtx) -> ConstraintUpdate {
        ConstraintUpdate::continue_()
    }

    fn on_processed(&self, _info: &RequestInfo) -> ConstraintUpdate {
        let n = self.processed.fetch_add(1, Ordering::SeqCst) + 1;
        if n >= self.limit {
            ConstraintUpdate::stop(SchedulerAction::StopQueuing, self.stopping_scope)
        } else {
            ConstraintUpdate::continue_()
        }
    }

    fn evaluate_time(&self) -> ConstraintUpdate {
        ConstraintUpdate::continue_()
    }
}

pub struct MaxDurationConstraint {
    seconds: f64,
    start: Instant,
    stopping_scope: StoppingScope,
}

impl MaxDurationConstraint {
    pub fn new(seconds: f64, stopping_scope: StoppingScope) -> Self {
        Self {
            seconds,
            start: Instant::now(),
            stopping_scope,
        }
    }
}

impl Constraint for MaxDurationConstraint {
    fn on_created(&self, _ctx: &ConstraintStartCtx) -> ConstraintUpdate {
        self.evaluate_time()
    }

    fn on_processed(&self, _info: &RequestInfo) -> ConstraintUpdate {
        self.evaluate_time()
    }

    fn evaluate_time(&self) -> ConstraintUpdate {
        // `seconds <= 0` means no duration limit (used by override sweeps).
        if self.seconds <= 0.0 {
            return ConstraintUpdate::continue_();
        }
        if self.start.elapsed().as_secs_f64() >= self.seconds {
            ConstraintUpdate::stop(SchedulerAction::StopAll, self.stopping_scope)
        } else {
            ConstraintUpdate::continue_()
        }
    }
}

pub struct CompositeConstraint {
    inner: Vec<Arc<dyn Constraint>>,
    /// Sticky: once any stop with scope All fires, remember it for the strategy result.
    stop_scope_all: std::sync::atomic::AtomicBool,
}

impl CompositeConstraint {
    pub fn from_args(args: &[ConstraintArgs], strategy_index: usize) -> Self {
        let mut inner: Vec<Arc<dyn Constraint>> = Vec::new();
        for c in args {
            match c {
                ConstraintArgs::MaxRequests {
                    count: Some(count),
                    stopping_scope,
                } => {
                    let Some(limit) = constraint_value_u64(count, strategy_index) else {
                        continue;
                    };
                    // count == 0 would stop immediately; skip as "unset".
                    if limit > 0 {
                        inner.push(Arc::new(MaxRequestsConstraint::new(limit, *stopping_scope)));
                    }
                }
                ConstraintArgs::MinRequests {
                    count: Some(count),
                    stopping_scope,
                } => {
                    let Some(limit) = constraint_value_u64(count, strategy_index) else {
                        continue;
                    };
                    if limit > 0 {
                        inner.push(Arc::new(MinRequestsConstraint::new(limit, *stopping_scope)));
                    }
                }
                ConstraintArgs::MaxDuration {
                    seconds: Some(seconds),
                    stopping_scope,
                } => {
                    let Some(secs) = constraint_value_f64(seconds, strategy_index) else {
                        continue;
                    };
                    inner.push(Arc::new(MaxDurationConstraint::new(secs, *stopping_scope)));
                }
                ConstraintArgs::MaxErrors {
                    count: Some(count),
                    stopping_scope,
                } => {
                    let Some(limit) = constraint_value_u64(count, strategy_index) else {
                        continue;
                    };
                    if limit > 0 {
                        inner.push(Arc::new(MaxErrorsConstraint::new(limit, *stopping_scope)));
                    }
                }
                ConstraintArgs::MaxErrorRate {
                    rate: Some(rate),
                    window,
                    stopping_scope,
                } => {
                    let Some(r) = constraint_value_f64(rate, strategy_index) else {
                        continue;
                    };
                    inner.push(Arc::new(MaxErrorRateConstraint::new(
                        r,
                        *window,
                        *stopping_scope,
                    )));
                }
                ConstraintArgs::MaxGlobalErrorRate {
                    rate: Some(rate),
                    minimum,
                    stopping_scope,
                } => {
                    let Some(r) = constraint_value_f64(rate, strategy_index) else {
                        continue;
                    };
                    inner.push(Arc::new(MaxGlobalErrorRateConstraint::new(
                        r,
                        *minimum,
                        *stopping_scope,
                    )));
                }
                ConstraintArgs::OverSaturation {
                    mode,
                    min_seconds,
                    max_window_seconds,
                    moe_threshold,
                    minimum_ttft,
                    maximum_window_ratio,
                    minimum_window_size,
                    confidence,
                    stopping_scope,
                } => {
                    let enforce = matches!(mode, OverSaturationMode::Enforce);
                    inner.push(Arc::new(OverSaturationConstraint::new(
                        *min_seconds,
                        *minimum_ttft,
                        *max_window_seconds,
                        *moe_threshold,
                        *maximum_window_ratio,
                        *minimum_window_size,
                        *confidence,
                        enforce,
                        *stopping_scope,
                    )));
                }
                ConstraintArgs::MaxRequests { count: None, .. }
                | ConstraintArgs::MinRequests { count: None, .. }
                | ConstraintArgs::MaxDuration { seconds: None, .. }
                | ConstraintArgs::MaxErrors { count: None, .. }
                | ConstraintArgs::MaxErrorRate { rate: None, .. }
                | ConstraintArgs::MaxGlobalErrorRate { rate: None, .. } => {
                    // Validated earlier when building the scenario.
                }
            }
        }
        Self {
            inner,
            stop_scope_all: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn combine(actions: impl IntoIterator<Item = ConstraintUpdate>) -> ConstraintUpdate {
        let mut stop_all = false;
        let mut stop_queue = false;
        let mut admitted = true;
        // Track scope per action: a Current-scoped StopAll must not inherit
        // All from a different constraint that only stopped queuing.
        let mut stop_all_scope_all = false;
        let mut stop_queue_scope_all = false;
        for u in actions {
            admitted &= u.admitted;
            match u.action {
                SchedulerAction::StopAll => {
                    stop_all = true;
                    stop_all_scope_all |= u.stopping_scope == StoppingScope::All;
                }
                SchedulerAction::StopQueuing => {
                    stop_queue = true;
                    stop_queue_scope_all |= u.stopping_scope == StoppingScope::All;
                }
                SchedulerAction::Continue => {}
            }
        }
        let (action, scope_all) = if stop_all {
            (SchedulerAction::StopAll, stop_all_scope_all)
        } else if stop_queue {
            (SchedulerAction::StopQueuing, stop_queue_scope_all)
        } else {
            (SchedulerAction::Continue, false)
        };
        let stopping_scope = if scope_all {
            StoppingScope::All
        } else {
            StoppingScope::Current
        };
        ConstraintUpdate {
            action,
            stopping_scope,
            admitted,
        }
    }

    fn record_scope(&self, update: ConstraintUpdate) -> ConstraintUpdate {
        if update.action != SchedulerAction::Continue && update.stopping_scope == StoppingScope::All
        {
            self.stop_scope_all.store(true, Ordering::SeqCst);
        }
        update
    }

    /// True if any stop with `stopping_scope=all` has fired this strategy.
    pub fn triggered_stop_all_scope(&self) -> bool {
        self.stop_scope_all.load(Ordering::SeqCst)
    }

    pub fn saturation_metadata(&self) -> Option<SaturationSnapshot> {
        self.inner.iter().find_map(|c| c.saturation_metadata())
    }

    pub fn on_created(&self, ctx: &ConstraintStartCtx) -> ConstraintUpdate {
        self.record_scope(Self::combine(self.inner.iter().map(|c| c.on_created(ctx))))
    }

    pub fn on_processed(&self, info: &RequestInfo) -> ConstraintUpdate {
        self.record_scope(Self::combine(
            self.inner.iter().map(|c| c.on_processed(info)),
        ))
    }

    pub fn evaluate_time(&self) -> ConstraintUpdate {
        self.record_scope(Self::combine(self.inner.iter().map(|c| c.evaluate_time())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use guidellm_schemas::RequestStatus;

    /// Override sweeps use seconds=0 to mean "no duration limit".
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn zero_seconds_means_no_duration_limit() {
        let c = MaxDurationConstraint::new(0.0, StoppingScope::Current);
        assert_eq!(c.evaluate_time().action, SchedulerAction::Continue);
        assert_eq!(
            c.on_created(&ConstraintStartCtx {
                concurrent_requests: 1,
                elapsed_secs: 100.0,
            })
            .action,
            SchedulerAction::Continue
        );
    }

    /// max_errors stops after the configured absolute error count.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_errors_stops_at_limit() {
        let c = MaxErrorsConstraint::new(2, StoppingScope::All);
        let info = RequestInfo {
            status: RequestStatus::Errored,
            ..Default::default()
        };
        assert_eq!(c.on_processed(&info).action, SchedulerAction::Continue);
        let u = c.on_processed(&info);
        assert_eq!(u.action, SchedulerAction::StopAll);
        assert_eq!(u.stopping_scope, StoppingScope::All);
    }

    /// Sliding-window error rate enforces only after the window is full.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_error_rate_requires_full_window() {
        let c = MaxErrorRateConstraint::new(0.5, 4, StoppingScope::Current);
        let err = RequestInfo {
            status: RequestStatus::Errored,
            ..Default::default()
        };
        let ok = RequestInfo {
            status: RequestStatus::Completed,
            ..Default::default()
        };

        // 2 errors in first 3 → not yet at window size
        assert_eq!(c.on_processed(&err).action, SchedulerAction::Continue);
        assert_eq!(c.on_processed(&err).action, SchedulerAction::Continue);
        assert_eq!(c.on_processed(&ok).action, SchedulerAction::Continue);
        // 4th fills window with 2/4 = 0.5 → stop
        let u = c.on_processed(&ok);
        assert_eq!(u.action, SchedulerAction::StopAll);
    }

    /// Global error rate waits for the minimum processed count.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_global_error_rate_respects_minimum() {
        let c = MaxGlobalErrorRateConstraint::new(0.5, 3, StoppingScope::Current);
        let err = RequestInfo {
            status: RequestStatus::Errored,
            ..Default::default()
        };
        let ok = RequestInfo {
            status: RequestStatus::Completed,
            ..Default::default()
        };

        assert_eq!(c.on_processed(&err).action, SchedulerAction::Continue); // 1/1 but min=3
        assert_eq!(c.on_processed(&err).action, SchedulerAction::Continue); // 2/2
        let u = c.on_processed(&ok); // 2/3 >= 0.5 and min met
        assert_eq!(u.action, SchedulerAction::StopAll);
    }

    /// Creating the limit reserves the last slot and closes queuing; later
    /// creates are rejected; processing the limit stops the run.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_requests_create_then_process() {
        let c = MaxRequestsConstraint::new(2, StoppingScope::Current);
        let ctx = ConstraintStartCtx {
            concurrent_requests: 0,
            elapsed_secs: 0.0,
        };
        let first = c.on_created(&ctx);
        assert_eq!(first.action, SchedulerAction::Continue);
        assert!(first.admitted);
        let last = c.on_created(&ctx);
        assert_eq!(last.action, SchedulerAction::StopQueuing);
        assert!(last.admitted);
        let rejected = c.on_created(&ctx);
        assert_eq!(rejected.action, SchedulerAction::StopQueuing);
        assert!(!rejected.admitted);
        assert_eq!(
            c.on_processed(&RequestInfo::default()).action,
            SchedulerAction::Continue
        );
        assert_eq!(
            c.on_processed(&RequestInfo::default()).action,
            SchedulerAction::StopAll
        );
    }

    /// Concurrent reservations admit exactly the budget and never more.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_requests_reservation_is_strict_under_contention() {
        const LIMIT: u64 = 37;
        const THREADS: usize = 16;
        const CALLS: usize = 500;
        let c = Arc::new(MaxRequestsConstraint::new(LIMIT, StoppingScope::Current));
        let ctx = ConstraintStartCtx {
            concurrent_requests: 1,
            elapsed_secs: 0.0,
        };
        let admitted = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let c = Arc::clone(&c);
            let admitted = Arc::clone(&admitted);
            handles.push(std::thread::spawn(move || {
                for _ in 0..CALLS {
                    if c.on_created(&ctx).admitted {
                        admitted.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("reservation thread panicked");
        }

        assert_eq!(admitted.load(Ordering::SeqCst), LIMIT);
    }

    /// Creating past the limit does not stop; processing it only closes the queue.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn min_requests_waits_for_processed() {
        let c = MinRequestsConstraint::new(2, StoppingScope::Current);
        let ctx = ConstraintStartCtx {
            concurrent_requests: 1,
            elapsed_secs: 0.0,
        };
        assert_eq!(c.on_created(&ctx).action, SchedulerAction::Continue);
        assert_eq!(c.on_created(&ctx).action, SchedulerAction::Continue);
        assert_eq!(c.on_created(&ctx).action, SchedulerAction::Continue);
        assert_eq!(
            c.on_processed(&RequestInfo::default()).action,
            SchedulerAction::Continue
        );
        let stop = c.on_processed(&RequestInfo::default());
        assert_eq!(stop.action, SchedulerAction::StopQueuing);
        assert_ne!(stop.action, SchedulerAction::StopAll);
    }

    /// The combined scope belongs to the action that wins, not any other
    /// constraint that happened to fire with a wider scope.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn combine_uses_scope_of_the_winning_action() {
        let combined = CompositeConstraint::combine([
            ConstraintUpdate {
                action: SchedulerAction::StopQueuing,
                stopping_scope: StoppingScope::All,
                admitted: true,
            },
            ConstraintUpdate {
                action: SchedulerAction::StopAll,
                stopping_scope: StoppingScope::Current,
                admitted: true,
            },
        ]);
        assert_eq!(combined.action, SchedulerAction::StopAll);
        assert_eq!(combined.stopping_scope, StoppingScope::Current);
        assert!(combined.admitted);

        let combined = CompositeConstraint::combine([
            ConstraintUpdate {
                action: SchedulerAction::StopAll,
                stopping_scope: StoppingScope::All,
                admitted: true,
            },
            ConstraintUpdate {
                action: SchedulerAction::StopQueuing,
                stopping_scope: StoppingScope::Current,
                admitted: true,
            },
        ]);
        assert_eq!(combined.action, SchedulerAction::StopAll);
        assert_eq!(combined.stopping_scope, StoppingScope::All);
        assert!(combined.admitted);

        let combined = CompositeConstraint::combine([
            ConstraintUpdate::continue_(),
            ConstraintUpdate::reject(StoppingScope::Current),
        ]);
        assert_eq!(combined.action, SchedulerAction::StopQueuing);
        assert!(!combined.admitted);
    }

    /// Composite sticky-records stopping_scope=all when any stop fires with All.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn composite_records_stopping_scope_all() {
        let args = [ConstraintArgs::MaxErrors {
            count: Some(guidellm_config::ConstraintValue::Scalar(1)),
            stopping_scope: StoppingScope::All,
        }];
        let composite = CompositeConstraint::from_args(&args, 0);
        let info = RequestInfo {
            status: RequestStatus::Errored,
            ..Default::default()
        };
        let u = composite.on_processed(&info);
        assert_eq!(u.action, SchedulerAction::StopAll);
        assert_eq!(u.stopping_scope, StoppingScope::All);
        assert!(composite.triggered_stop_all_scope());
    }
}
