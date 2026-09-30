//! Error-count and error-rate constraints.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

use guidellm_config::StoppingScope;
use guidellm_schemas::{RequestInfo, RequestStatus};
use parking_lot::Mutex;

use super::{Constraint, ConstraintStartCtx, ConstraintUpdate, SchedulerAction};

/// Stop when absolute errored request count reaches the limit.
pub struct MaxErrorsConstraint {
    limit: u64,
    errors: AtomicU64,
    stopping_scope: StoppingScope,
}

impl MaxErrorsConstraint {
    pub fn new(limit: u64, stopping_scope: StoppingScope) -> Self {
        Self {
            limit,
            errors: AtomicU64::new(0),
            stopping_scope,
        }
    }
}

impl Constraint for MaxErrorsConstraint {
    fn on_created(&self, _ctx: &ConstraintStartCtx) -> ConstraintUpdate {
        ConstraintUpdate::continue_()
    }

    fn on_processed(&self, info: &RequestInfo) -> ConstraintUpdate {
        if info.status != RequestStatus::Errored {
            return ConstraintUpdate::continue_();
        }
        let n = self.errors.fetch_add(1, Ordering::SeqCst) + 1;
        if n >= self.limit {
            // Python: stop queuing + stop_all processing.
            ConstraintUpdate::stop(SchedulerAction::StopAll, self.stopping_scope)
        } else {
            ConstraintUpdate::continue_()
        }
    }

    fn evaluate_time(&self) -> ConstraintUpdate {
        ConstraintUpdate::continue_()
    }
}

/// Sliding-window error rate; enforces after `window` requests are processed.
pub struct MaxErrorRateConstraint {
    rate: f64,
    window: u64,
    stopping_scope: StoppingScope,
    /// Recent error flags (true = errored).
    error_window: Mutex<VecDeque<bool>>,
    processed: AtomicU64,
}

impl MaxErrorRateConstraint {
    pub fn new(rate: f64, window: u64, stopping_scope: StoppingScope) -> Self {
        Self {
            rate,
            window,
            stopping_scope,
            error_window: Mutex::new(VecDeque::new()),
            processed: AtomicU64::new(0),
        }
    }
}

impl Constraint for MaxErrorRateConstraint {
    fn on_created(&self, _ctx: &ConstraintStartCtx) -> ConstraintUpdate {
        ConstraintUpdate::continue_()
    }

    fn on_processed(&self, info: &RequestInfo) -> ConstraintUpdate {
        match info.status {
            RequestStatus::Completed | RequestStatus::Errored | RequestStatus::Cancelled => {}
            _ => return ConstraintUpdate::continue_(),
        }

        let processed = self.processed.fetch_add(1, Ordering::SeqCst) + 1;
        let is_error = info.status == RequestStatus::Errored;

        let mut window = self.error_window.lock();
        window.push_back(is_error);
        while window.len() as u64 > self.window {
            window.pop_front();
        }

        let window_requests = window.len() as u64;
        let error_count = window.iter().filter(|&&e| e).count() as u64;
        let error_rate = if window_requests > 0 {
            error_count as f64 / window_requests as f64
        } else {
            0.0
        };

        let exceeded_min = processed >= self.window;
        let exceeded_rate = error_rate >= self.rate;
        if exceeded_min && exceeded_rate {
            ConstraintUpdate::stop(SchedulerAction::StopAll, self.stopping_scope)
        } else {
            ConstraintUpdate::continue_()
        }
    }

    fn evaluate_time(&self) -> ConstraintUpdate {
        ConstraintUpdate::continue_()
    }
}

/// Global error rate across all processed requests after `minimum` samples.
pub struct MaxGlobalErrorRateConstraint {
    rate: f64,
    minimum: u64,
    stopping_scope: StoppingScope,
    processed: AtomicU64,
    errored: AtomicU64,
}

impl MaxGlobalErrorRateConstraint {
    pub fn new(rate: f64, minimum: u64, stopping_scope: StoppingScope) -> Self {
        Self {
            rate,
            minimum,
            stopping_scope,
            processed: AtomicU64::new(0),
            errored: AtomicU64::new(0),
        }
    }
}

impl Constraint for MaxGlobalErrorRateConstraint {
    fn on_created(&self, _ctx: &ConstraintStartCtx) -> ConstraintUpdate {
        ConstraintUpdate::continue_()
    }

    fn on_processed(&self, info: &RequestInfo) -> ConstraintUpdate {
        // Count all finished outcomes toward processed (completed/errored/cancelled).
        match info.status {
            RequestStatus::Completed | RequestStatus::Errored | RequestStatus::Cancelled => {}
            _ => return ConstraintUpdate::continue_(),
        }

        let processed = self.processed.fetch_add(1, Ordering::SeqCst) + 1;
        if info.status == RequestStatus::Errored {
            self.errored.fetch_add(1, Ordering::SeqCst);
        }
        let errored = self.errored.load(Ordering::SeqCst);

        let exceeded_min = processed >= self.minimum;
        let error_rate = if processed > 0 {
            errored as f64 / processed as f64
        } else {
            0.0
        };
        if exceeded_min && error_rate >= self.rate {
            ConstraintUpdate::stop(SchedulerAction::StopAll, self.stopping_scope)
        } else {
            ConstraintUpdate::continue_()
        }
    }

    fn evaluate_time(&self) -> ConstraintUpdate {
        ConstraintUpdate::continue_()
    }
}
