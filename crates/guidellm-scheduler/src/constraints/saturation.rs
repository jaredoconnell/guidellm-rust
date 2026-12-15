//! Over-saturation detection (OSD) via concurrent + TTFT slope analysis.
//!
//! Port of upstream `guidellm.scheduler.constraints.saturation`.

use std::collections::HashSet;

use guidellm_config::StoppingScope;
use guidellm_schemas::{RequestInfo, RequestStatus};
use parking_lot::Mutex;
use tracing::info;

use super::{Constraint, ConstraintStartCtx, ConstraintUpdate, SchedulerAction};

/// Approximate t-distribution PPF (Abramowitz & Stegun / Cornish-Fisher).
pub fn approx_t_ppf(p: f64, df: f64) -> f64 {
    let dof = df;
    if dof <= 0.0 {
        return f64::NAN;
    }

    let c = [2.515517, 0.802853, 0.010328];
    let d = [1.432788, 0.189269, 0.001308];

    let z = if p < 0.5 {
        let t = (-2.0 * p.ln()).sqrt();
        -(t - ((c[2] * t + c[1]) * t + c[0]) / (((d[2] * t + d[1]) * t + d[0]) * t + 1.0))
    } else {
        let t = (-2.0 * (1.0 - p).ln()).sqrt();
        t - ((c[2] * t + c[1]) * t + c[0]) / (((d[2] * t + d[1]) * t + d[0]) * t + 1.0)
    };

    let z2 = z * z;
    let z3 = z2 * z;
    let z4 = z3 * z;
    let g1 = (z3 + z) / 4.0;
    let g2 = (5.0 * z4 + 16.0 * z3 + 3.0 * z2) / 96.0;
    z + g1 / dof + g2 / (dof * dof)
}

/// Online linear-regression slope checker with margin-of-error test.
#[derive(Debug, Clone)]
pub struct SlopeChecker {
    n: f64,
    sum_x: f64,
    sum_y: f64,
    sum_xy: f64,
    sum_x2: f64,
    sum_y2: f64,
    moe_threshold: f64,
    eps: f64,
    confidence: f64,
    pub slope: Option<f64>,
    pub margin_of_error: Option<f64>,
}

impl SlopeChecker {
    pub fn new(moe_threshold: f64, confidence: f64, eps: f64) -> Self {
        Self {
            n: 0.0,
            sum_x: 0.0,
            sum_y: 0.0,
            sum_xy: 0.0,
            sum_x2: 0.0,
            sum_y2: 0.0,
            moe_threshold,
            eps,
            confidence,
            slope: None,
            margin_of_error: None,
        }
    }

    pub fn n(&self) -> f64 {
        self.n
    }

    pub fn add_data_point(&mut self, x_new: f64, y_new: f64) {
        self.n += 1.0;
        self.sum_x += x_new;
        self.sum_y += y_new;
        self.sum_xy += x_new * y_new;
        self.sum_x2 += x_new * x_new;
        self.sum_y2 += y_new * y_new;
    }

    pub fn remove_data_point(&mut self, x_old: f64, y_old: f64) {
        self.n -= 1.0;
        self.sum_x -= x_old;
        self.sum_y -= y_old;
        self.sum_xy -= x_old * y_old;
        self.sum_x2 -= x_old * x_old;
        self.sum_y2 -= y_old * y_old;
    }

    /// True if slope is positive and MOE is below the threshold.
    ///
    /// Fits an online least-squares line over the retained window, then
    /// computes the relative margin of error from the residual variance.
    /// `effective_n` is the sample count after window trimming and is clamped
    /// by the caller; fewer than three samples cannot support a slope.
    pub fn check_slope(&mut self, effective_n: f64) -> bool {
        const MINIMAL_N: f64 = 3.0;
        if effective_n < MINIMAL_N {
            return false;
        }

        let centered_sum_xx = self.sum_x2 - (self.sum_x * self.sum_x) / self.n;
        let centered_sum_xy = self.sum_xy - (self.sum_x * self.sum_y) / self.n;
        let centered_sum_yy = self.sum_y2 - (self.sum_y * self.sum_y) / self.n;
        let centered_sum_xx_safe = centered_sum_xx.max(self.eps);

        let slope = centered_sum_xy / centered_sum_xx_safe;
        let residual_sum_of_squares =
            (centered_sum_yy - (centered_sum_xy * centered_sum_xy / centered_sum_xx_safe)).max(0.0);

        let dof = effective_n - 2.0;
        let residual_variance = residual_sum_of_squares / dof;
        let standard_error = (residual_variance / centered_sum_xx_safe).sqrt();

        let alpha = 1.0 - self.confidence;
        let t_crit = approx_t_ppf(1.0 - alpha / 2.0, dof);
        let margin_of_error = t_crit * standard_error / slope.max(self.eps);

        self.slope = Some(slope);
        self.margin_of_error = Some(margin_of_error);
        slope > 0.0 && margin_of_error < self.moe_threshold
    }
}

#[derive(Clone)]
struct StartedPoint {
    concurrent: f64,
    duration: f64,
}

#[derive(Clone)]
struct FinishedPoint {
    ttft: f64,
    duration: f64,
}

struct OverSaturationState {
    duration: f64,
    started_requests: Vec<StartedPoint>,
    finished_requests: Vec<FinishedPoint>,
    ttft_violations_counter: u64,
    total_finished_ever: u64,
    total_started_ever: u64,
    ttft_reported_request_ids: HashSet<String>,
    concurrent_slope_checker: SlopeChecker,
    ttft_slope_checker: SlopeChecker,
}

/// Detects over-saturation via concurrent-request and TTFT slope growth.
pub struct OverSaturationConstraint {
    minimum_duration: f64,
    minimum_ttft: f64,
    maximum_window_seconds: f64,
    maximum_window_ratio: f64,
    minimum_window_size: f64,
    enforce: bool,
    stopping_scope: StoppingScope,
    start: std::time::Instant,
    state: Mutex<OverSaturationState>,
}

impl OverSaturationConstraint {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        minimum_duration: f64,
        minimum_ttft: f64,
        maximum_window_seconds: f64,
        moe_threshold: f64,
        maximum_window_ratio: f64,
        minimum_window_size: u64,
        confidence: f64,
        enforce: bool,
        stopping_scope: StoppingScope,
    ) -> Self {
        let eps = 1e-12;
        Self {
            minimum_duration,
            minimum_ttft,
            maximum_window_seconds,
            maximum_window_ratio,
            minimum_window_size: minimum_window_size as f64,
            enforce,
            stopping_scope,
            start: std::time::Instant::now(),
            state: Mutex::new(OverSaturationState {
                duration: 0.0,
                started_requests: Vec::new(),
                finished_requests: Vec::new(),
                ttft_violations_counter: 0,
                total_finished_ever: 0,
                total_started_ever: 0,
                ttft_reported_request_ids: HashSet::new(),
                concurrent_slope_checker: SlopeChecker::new(moe_threshold, confidence, eps),
                ttft_slope_checker: SlopeChecker::new(moe_threshold, confidence, eps),
            }),
        }
    }

    fn remove_finished(state: &mut OverSaturationState, minimum_ttft: f64) {
        let request = state.finished_requests.remove(0);
        if request.ttft > minimum_ttft {
            state.ttft_violations_counter = state.ttft_violations_counter.saturating_sub(1);
        }
        state
            .ttft_slope_checker
            .remove_data_point(request.duration, request.ttft);
    }

    fn remove_started(state: &mut OverSaturationState) {
        let request = state.started_requests.remove(0);
        state
            .concurrent_slope_checker
            .remove_data_point(request.duration, request.concurrent);
    }

    fn update_duration(&self, state: &mut OverSaturationState, duration: f64) {
        state.duration = duration;

        // Trim both windows by count (a fraction of all requests ever seen)
        // and by age. The two loops are independent: the first bounds memory,
        // the second bounds how much stale traffic can influence the slope.
        let max_finished = (state.total_finished_ever as f64 * self.maximum_window_ratio) as usize;
        while state.finished_requests.len() > max_finished {
            Self::remove_finished(state, self.minimum_ttft);
        }
        while let Some(first) = state.finished_requests.first() {
            if duration - first.duration > self.maximum_window_seconds {
                Self::remove_finished(state, self.minimum_ttft);
            } else {
                break;
            }
        }

        let max_started = (state.total_started_ever as f64 * self.maximum_window_ratio) as usize;
        while state.started_requests.len() > max_started {
            Self::remove_started(state);
        }
        while let Some(first) = state.started_requests.first() {
            if duration - first.duration > self.maximum_window_seconds {
                Self::remove_started(state);
            } else {
                break;
            }
        }
    }

    fn check_alert(state: &mut OverSaturationState, this: &Self) -> bool {
        // Five gates: minimum duration, enough TTFT samples relative to
        // violations, minimum TTFT window, sufficient concurrency samples, and
        // then one or both slope checks. The TTFT violation counter uses
        // `n > 2 * violations` so early noisy samples cannot trip the alert.
        let concurrent_n = state.duration.min(state.concurrent_slope_checker.n());
        let ttft_n = state.duration.min(state.ttft_slope_checker.n());

        if state.duration < this.minimum_duration
            || state.ttft_slope_checker.n() > (state.ttft_violations_counter as f64) * 2.0
            || state.duration < this.minimum_ttft
            || concurrent_n < this.minimum_window_size
        {
            return false;
        }

        let is_concurrent_slope_positive = state.concurrent_slope_checker.check_slope(concurrent_n);

        if ttft_n < this.minimum_window_size {
            return is_concurrent_slope_positive;
        }

        let is_ttft_slope_positive = state.ttft_slope_checker.check_slope(ttft_n);
        is_concurrent_slope_positive && is_ttft_slope_positive
    }

    fn evaluate_locked(&self, state: &mut OverSaturationState, duration: f64) -> ConstraintUpdate {
        self.update_duration(state, duration);
        let is_over_saturated = Self::check_alert(state, self);

        if is_over_saturated {
            info!(
                ttft_slope = ?state.ttft_slope_checker.slope,
                ttft_slope_moe = ?state.ttft_slope_checker.margin_of_error,
                concurrent_slope = ?state.concurrent_slope_checker.slope,
                concurrent_slope_moe = ?state.concurrent_slope_checker.margin_of_error,
                "over-saturation detected"
            );
        }

        if is_over_saturated && self.enforce {
            ConstraintUpdate::stop(SchedulerAction::StopAll, self.stopping_scope)
        } else {
            ConstraintUpdate::continue_()
        }
    }
}

impl Constraint for OverSaturationConstraint {
    fn on_created(&self, ctx: &ConstraintStartCtx) -> ConstraintUpdate {
        let duration = if ctx.elapsed_secs > 0.0 {
            ctx.elapsed_secs
        } else {
            self.start.elapsed().as_secs_f64()
        };
        let mut state = self.state.lock();
        state.total_started_ever += 1;
        state.started_requests.push(StartedPoint {
            concurrent: ctx.concurrent_requests as f64,
            duration,
        });
        state
            .concurrent_slope_checker
            .add_data_point(duration, ctx.concurrent_requests as f64);
        self.evaluate_locked(&mut state, duration)
    }

    fn on_processed(&self, info: &RequestInfo) -> ConstraintUpdate {
        let duration = self.start.elapsed().as_secs_f64();
        let mut state = self.state.lock();

        // Python records TTFT on first_token or completed.
        if matches!(
            info.status,
            RequestStatus::Completed | RequestStatus::InProgress
        ) {
            if let (Some(start), Some(first)) = (
                info.timings.request_start,
                info.timings.first_token_iteration,
            ) {
                if state
                    .ttft_reported_request_ids
                    .insert(info.request_id.clone())
                {
                    let ttft = first - start;
                    state.total_finished_ever += 1;
                    state
                        .finished_requests
                        .push(FinishedPoint { ttft, duration });
                    if ttft > self.minimum_ttft {
                        state.ttft_violations_counter += 1;
                    }
                    state.ttft_slope_checker.add_data_point(duration, ttft);
                }
            }
        }

        self.evaluate_locked(&mut state, duration)
    }

    fn evaluate_time(&self) -> ConstraintUpdate {
        let duration = self.start.elapsed().as_secs_f64();
        let mut state = self.state.lock();
        self.evaluate_locked(&mut state, duration)
    }

    fn saturation_metadata(&self) -> Option<super::SaturationSnapshot> {
        let duration = self.start.elapsed().as_secs_f64();
        let mut state = self.state.lock();
        self.update_duration(&mut state, duration);
        let is_over_saturated = Self::check_alert(&mut state, self);
        Some(super::SaturationSnapshot {
            is_over_saturated,
            concurrent_slope: state.concurrent_slope_checker.slope,
            concurrent_slope_moe: state.concurrent_slope_checker.margin_of_error,
            concurrent_n: state.concurrent_slope_checker.n(),
            ttft_slope: state.ttft_slope_checker.slope,
            ttft_slope_moe: state.ttft_slope_checker.margin_of_error,
            ttft_n: state.ttft_slope_checker.n(),
            ttft_violations: state.ttft_violations_counter,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Approx t-PPF returns a finite value for common confidence levels.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn approx_t_ppf_finite() {
        let t = approx_t_ppf(0.975, 10.0);
        assert!(t.is_finite());
        assert!(t > 1.0);
    }

    /// Positive linear slope with low noise triggers check_slope.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn slope_checker_detects_positive_slope() {
        let mut checker = SlopeChecker::new(2.0, 0.95, 1e-12);
        for i in 0..20 {
            let x = i as f64;
            checker.add_data_point(x, x * 2.0);
        }
        assert!(checker.check_slope(20.0));
        assert!(checker.slope.unwrap() > 0.0);
    }

    /// Monitor mode never requests StopAll.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn monitor_mode_does_not_stop() {
        let c = OverSaturationConstraint::new(
            0.0,
            0.0,
            120.0,
            2.0,
            0.75,
            1,
            0.95,
            false,
            StoppingScope::All,
        );
        assert_eq!(c.evaluate_time().action, SchedulerAction::Continue);
    }

    /// Flat series should not report a significant positive slope.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn slope_checker_flat_is_not_positive() {
        let mut checker = SlopeChecker::new(2.0, 0.95, 1e-12);
        for i in 0..20 {
            checker.add_data_point(i as f64, 5.0);
        }
        assert!(!checker.check_slope(20.0));
    }
}
