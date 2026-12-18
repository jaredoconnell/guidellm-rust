//! Profile strategy sequences: static lists, sweep, goodput search, and knee.

use guidellm_config::{ProfileArgs, SweepStrategyType};
use guidellm_scheduler::{ArrivalPlan, RampScope, StrategyConfig, StrategyStopReason};
use guidellm_schemas::GenerativeMetrics;
use serde_json::{json, Value};

use crate::knee::{self, KneeSample};

/// Drives the sequence of strategies a profile runs, including adaptive
/// profiles (sweep/goodput/knee) that choose their next strategy based on
/// the previous one's measured metrics rather than a fixed list up front.
pub struct ProfileDriver {
    profile: ProfileArgs,
    seed: u64,
    state: State,
}

enum State {
    /// Fixed strategy lists (synchronous/concurrent/constant/poisson/throughput):
    /// `next` just advances through `profile.planned_strategy_count()`.
    Static {
        next: usize,
        stopped: bool,
    },
    Sweep(SweepState),
    Goodput(GoodputState),
    Knee(KneeState),
}

/// Sweep progresses sync -> throughput -> a series of async (constant/poisson)
/// rates interpolated between the sync and throughput-measured rates.
struct SweepState {
    stage: SweepStage,
    sync_rate: f64,
    rates: Vec<f64>,
    rate_index: usize,
}

enum SweepStage {
    Sync,
    Throughput,
    Async,
    Done,
}

/// Binary-search-like escalation over concurrency to find the highest stream
/// count still meeting the goodput SLO (`best`) and lowest known failing one (`worst`).
struct GoodputState {
    next: Option<u64>,
    probes: Vec<Value>,
    best: Option<u64>,
    worst: Option<u64>,
    stop_reason: Option<String>,
    done: u32,
}

/// Runs the resolved initial concurrency points first, analyzes for a
/// throughput knee, then (if adaptive) appends extra probe points from
/// [`knee::adaptive_plan`] onto `queue` before continuing.
struct KneeState {
    queue: Vec<u64>,
    initial_len: usize,
    ran: usize,
    samples: Vec<KneeSample>,
    initial: Option<Value>,
    plan: Option<Value>,
    finished: bool,
}

impl ProfileDriver {
    pub fn new(profile: &ProfileArgs, seed: u64) -> Self {
        let state = match profile {
            ProfileArgs::Sweep { .. } => State::Sweep(SweepState {
                stage: SweepStage::Sync,
                sync_rate: 0.0,
                rates: Vec::new(),
                rate_index: 0,
            }),
            ProfileArgs::Goodput {
                initial_streams, ..
            } => State::Goodput(GoodputState {
                next: Some(*initial_streams),
                probes: Vec::new(),
                best: None,
                worst: None,
                stop_reason: None,
                done: 0,
            }),
            ProfileArgs::Knee(args) => {
                let streams = args.resolved_initial_streams();
                State::Knee(KneeState {
                    initial_len: streams.len(),
                    queue: streams,
                    ran: 0,
                    samples: Vec::new(),
                    initial: None,
                    plan: None,
                    finished: false,
                })
            }
            _ => State::Static {
                next: 0,
                stopped: false,
            },
        };
        Self {
            profile: profile.clone(),
            seed,
            state,
        }
    }

    /// Produce the next strategy to run, or `None` if the profile is done.
    pub fn next_strategy(&mut self, index: usize) -> Option<StrategyConfig> {
        match &mut self.state {
            State::Static { next, stopped } => {
                if *stopped || *next >= self.profile.planned_strategy_count() {
                    return None;
                }
                let strategy = StrategyConfig::from_profile(&self.profile, *next, self.seed);
                *next += 1;
                Some(retarget(strategy, index))
            }
            State::Sweep(sweep) => sweep_next(&self.profile, sweep, self.seed, index),
            State::Goodput(search) => {
                let streams = search.next?;
                if let ProfileArgs::Goodput { max_probes, .. } = &self.profile {
                    if search.done >= *max_probes {
                        search.stop_reason = Some("max_probes_exhausted".into());
                        search.next = None;
                        return None;
                    }
                }
                Some(concurrent_strategy(
                    &self.profile,
                    streams,
                    index,
                    self.seed,
                ))
            }
            State::Knee(knee) => {
                if knee.finished || knee.ran >= knee.queue.len() {
                    return None;
                }
                let streams = knee.queue[knee.ran];
                Some(concurrent_strategy(
                    &self.profile,
                    streams,
                    index,
                    self.seed,
                ))
            }
        }
    }

    /// Feed back the result of the just-run strategy so adaptive profiles can
    /// decide what to run next (or that they're done).
    pub fn observe(
        &mut self,
        stop: StrategyStopReason,
        metrics: &GenerativeMetrics,
        saturation: Option<Value>,
        streams: u64,
    ) -> Result<(), String> {
        let aborted = stop == StrategyStopReason::ConstraintAll;
        match &mut self.state {
            State::Static { stopped, .. } => {
                if aborted {
                    *stopped = true;
                }
            }
            State::Sweep(sweep) => sweep_observe(&self.profile, sweep, metrics, aborted)?,
            State::Goodput(search) => {
                goodput_observe(&self.profile, search, metrics, streams, aborted)
            }
            State::Knee(knee) => {
                knee_observe(&self.profile, knee, metrics, streams, saturation, aborted)
            }
        }
        Ok(())
    }

    /// Extra per-profile summary attached to the report (goodput search
    /// trace, or knee detection analysis). `None` for non-adaptive profiles.
    pub fn conclusion(&self) -> Option<Value> {
        match &self.state {
            State::Goodput(search) => Some(json!({
                "probes": search.probes,
                "best_passing_streams": search.best,
                "lowest_failing_streams": search.worst,
                "stop_reason": search.stop_reason,
            })),
            State::Knee(knee) => {
                let initial = knee.initial.clone()?;
                let plan = knee.plan.clone()?;
                let final_analysis = knee::analyze_knee(&knee.samples);
                Some(json!({
                    "kind": "knee_detection",
                    "initial": initial,
                    "adaptive_plan": plan,
                    "final": final_analysis,
                }))
            }
            _ => None,
        }
    }
}

/// Fix up a strategy's reported index after it's been built independent of
/// the driver's running strategy count (adaptive profiles build strategies
/// without knowing their position up front).
fn retarget(mut strategy: StrategyConfig, index: usize) -> StrategyConfig {
    strategy.strategy_index = index;
    strategy
}

/// Build a closed-loop concurrent strategy at a specific `streams` count,
/// shared by the goodput search and knee detection drivers.
fn concurrent_strategy(
    profile: &ProfileArgs,
    streams: u64,
    index: usize,
    _seed: u64,
) -> StrategyConfig {
    let rampup = profile.rampup_duration();
    StrategyConfig {
        kind: "concurrent".into(),
        streams,
        strategy_index: index,
        warmup: profile.warmup(),
        cooldown: profile.cooldown(),
        session_limit: None,
        ramp_scope: RampScope::Requests,
        arrival: ArrivalPlan::ClosedLoop {
            permits: Some(streams),
            rampup_duration: rampup,
        },
    }
}

/// Build the strategy for a sweep's current stage: synchronous, then
/// throughput, then one of the interpolated async rates.
fn sweep_next(
    profile: &ProfileArgs,
    sweep: &mut SweepState,
    seed: u64,
    index: usize,
) -> Option<StrategyConfig> {
    let ProfileArgs::Sweep {
        max_concurrency,
        strategy_type,
        ..
    } = profile
    else {
        return None;
    };
    let rampup = profile.rampup_duration();
    match sweep.stage {
        SweepStage::Done => None,
        SweepStage::Sync => Some(StrategyConfig {
            kind: "synchronous".into(),
            streams: 1,
            strategy_index: index,
            warmup: profile.warmup(),
            cooldown: profile.cooldown(),
            session_limit: None,
            ramp_scope: RampScope::Requests,
            arrival: ArrivalPlan::ClosedLoop {
                permits: Some(1),
                rampup_duration: rampup,
            },
        }),
        SweepStage::Throughput => Some(StrategyConfig {
            kind: "throughput".into(),
            streams: max_concurrency.unwrap_or(0),
            strategy_index: index,
            warmup: profile.warmup(),
            cooldown: profile.cooldown(),
            session_limit: None,
            ramp_scope: RampScope::Requests,
            arrival: ArrivalPlan::ClosedLoop {
                permits: *max_concurrency,
                rampup_duration: rampup,
            },
        }),
        SweepStage::Async => {
            let rate = *sweep.rates.get(sweep.rate_index)?;
            let poisson = matches!(strategy_type, SweepStrategyType::Poisson);
            Some(StrategyConfig {
                kind: if poisson { "poisson" } else { "constant" }.into(),
                streams: max_concurrency.unwrap_or(0),
                strategy_index: index,
                warmup: profile.warmup(),
                cooldown: profile.cooldown(),
                session_limit: None,
                ramp_scope: RampScope::Requests,
                arrival: ArrivalPlan::OpenLoop {
                    rate,
                    poisson,
                    max_concurrency: *max_concurrency,
                    rampup_duration: if poisson { 0.0 } else { rampup },
                    seed,
                },
            })
        }
    }
}

/// Advance sweep state after one strategy finishes: record the sync rate,
/// then the throughput rate (used to build the interpolated async rate
/// list), then step through async rates until the list or the run is exhausted.
fn sweep_observe(
    profile: &ProfileArgs,
    sweep: &mut SweepState,
    metrics: &GenerativeMetrics,
    aborted: bool,
) -> Result<(), String> {
    let ProfileArgs::Sweep { sweep_size, .. } = profile else {
        return Ok(());
    };
    let rate = if metrics.duration_seconds > 0.0 {
        metrics.successful.request_count as f64 / metrics.duration_seconds
    } else {
        0.0
    };
    match sweep.stage {
        SweepStage::Sync => {
            sweep.sync_rate = rate;
            sweep.stage = SweepStage::Throughput;
        }
        SweepStage::Throughput => {
            if sweep.sync_rate <= 0.0 && rate <= 0.0 {
                return Err(
                    "invalid rates in sweep; aborting. Were there any successful requests?".into(),
                );
            }
            let points = linspace(
                sweep.sync_rate,
                rate,
                (*sweep_size as usize).saturating_sub(1),
            );
            sweep.rates = points.into_iter().skip(1).filter(|r| *r > 0.0).collect();
            sweep.stage = if sweep.rates.is_empty() {
                SweepStage::Done
            } else {
                SweepStage::Async
            };
        }
        SweepStage::Async => {
            sweep.rate_index += 1;
            if aborted || sweep.rate_index >= sweep.rates.len() {
                sweep.stage = SweepStage::Done;
            }
        }
        SweepStage::Done => {}
    }
    Ok(())
}

/// Record one goodput probe (with a Wilson confidence interval on attainment)
/// and decide the next concurrency to try via [`advance_goodput`], or set a
/// stop reason once the search has converged or exhausted its budget.
fn goodput_observe(
    profile: &ProfileArgs,
    search: &mut GoodputState,
    metrics: &GenerativeMetrics,
    streams: u64,
    aborted: bool,
) {
    let ProfileArgs::Goodput {
        target_attainment,
        max_streams,
        tolerance,
        confidence,
        ..
    } = profile
    else {
        return;
    };
    let attainment = metrics.slo_attainment.unwrap_or(0.0);
    let determined = metrics.slo_determined_requests;
    let successes = (attainment * determined as f64).round() as u64;
    let (lower, upper) = wilson_interval(successes, determined, *confidence);
    let passed = attainment >= *target_attainment;
    let resolved = lower >= *target_attainment || upper < *target_attainment;
    search.probes.push(json!({
        "streams": streams,
        "attainment": attainment,
        "attainment_lower": lower,
        "attainment_upper": upper,
        "determined_requests": determined,
        "goodput": metrics.request_goodput,
        "passed": passed,
        "resolved": resolved,
        "aborted": aborted,
    }));
    search.done += 1;
    if aborted {
        search.next = None;
        search.stop_reason = Some("constraint_stopped_escalation".into());
        return;
    }
    // The `aborted` branch above already returned, so execution only reaches
    // here when `!aborted`.
    if passed {
        search.best = Some(search.best.map(|b| b.max(streams)).unwrap_or(streams));
    } else {
        search.worst = Some(search.worst.map(|w| w.min(streams)).unwrap_or(streams));
    }
    search.next = advance_goodput(search.best, search.worst, *max_streams, *tolerance);
    if search.next.is_none() && search.stop_reason.is_none() {
        search.stop_reason = Some(stop_reason_for(search.best, search.worst, &search.probes));
    }
}

/// Pick the next concurrency to probe: double from the last passing point
/// until a failure is found (or `max_streams` is hit), halve from the first
/// failure until a pass is found, then bisect between known best/worst until
/// their gap is within `tolerance` of `best`.
fn advance_goodput(
    best: Option<u64>,
    worst: Option<u64>,
    max_streams: u64,
    tolerance: f64,
) -> Option<u64> {
    match (best, worst) {
        (best, None) => {
            let current = best.unwrap_or(0);
            if current == 0 || current >= max_streams {
                None
            } else {
                Some((current.saturating_mul(2)).min(max_streams))
            }
        }
        (None, Some(worst)) => {
            if worst <= 1 {
                None
            } else {
                Some(worst / 2)
            }
        }
        (Some(best), Some(worst)) => {
            let width = worst.saturating_sub(best);
            let limit = 1f64.max(tolerance * best as f64) as u64;
            if width <= limit.max(1) {
                None
            } else {
                Some((best + worst) / 2)
            }
        }
    }
}

/// Explain why the goodput search converged (or gave up): hit `max_streams`
/// with no failure, or stuck at the minimum with indeterminate/failing results.
fn stop_reason_for(best: Option<u64>, worst: Option<u64>, probes: &[Value]) -> String {
    let unresolved = probes
        .iter()
        .any(|p| p.get("resolved").and_then(|v| v.as_bool()) == Some(false));
    match (best, worst) {
        (_, None) => "max_streams_reached".into(),
        (None, Some(_)) if unresolved => "indeterminate_at_minimum".into(),
        (None, Some(_)) => "objectives_unmet_at_minimum".into(),
        (Some(_), Some(_)) => "converged".into(),
    }
}

/// Record one knee-detection probe. Once the initial configured `streams`
/// have all run (or the strategy aborted), run [`knee::analyze_knee`] and,
/// if adaptive refinement is enabled, enqueue [`knee::adaptive_plan`]'s extra
/// probe points onto the queue.
fn knee_observe(
    profile: &ProfileArgs,
    knee: &mut KneeState,
    metrics: &GenerativeMetrics,
    streams: u64,
    saturation: Option<Value>,
    aborted: bool,
) {
    let ProfileArgs::Knee(args) = profile else {
        return;
    };
    knee.samples.push(KneeSample {
        concurrency: streams as f64,
        output_tokens_per_second: Some(metrics.output_tokens_per_second),
        saturation,
    });
    knee.ran += 1;
    let initial_done = knee.ran >= knee.initial_len;
    if knee.initial.is_none() && (aborted || initial_done) {
        let analysis = knee::analyze_knee(&knee.samples);
        let measured = knee
            .samples
            .iter()
            .map(|s| s.concurrency as u64)
            .collect::<Vec<_>>();
        let plan = if aborted {
            json!({
                "status": "skipped",
                "reason": "An initial benchmark triggered a stopping_scope='all' constraint",
                "concurrencies": [],
            })
        } else if !args.adaptive {
            json!({
                "status": "skipped",
                "reason": "Adaptive refinement is disabled",
                "concurrencies": [],
            })
        } else {
            knee::adaptive_plan(&analysis, &measured, args.points_each_side, args.max_step)
        };
        if let Some(extra) = plan.get("concurrencies").and_then(|v| v.as_array()) {
            for value in extra {
                if let Some(n) = value.as_u64() {
                    knee.queue.push(n);
                }
            }
        }
        knee.initial = Some(analysis);
        knee.plan = Some(plan);
        if aborted {
            knee.finished = true;
        }
    } else if aborted {
        knee.finished = true;
    }
}

/// Evenly spaced values, matching `numpy.linspace` for `n >= 2`.
pub fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![start];
    }
    (0..n)
        .map(|i| start + (end - start) * (i as f64) / ((n - 1) as f64))
        .collect()
}

/// Wilson score confidence interval for a binomial proportion
/// (`successes`/`trials`), used to decide whether a goodput probe's
/// attainment is statistically resolved against the target.
pub fn wilson_interval(successes: u64, trials: u64, confidence: f64) -> (f64, f64) {
    if trials == 0 {
        return (0.0, 1.0);
    }
    let successes = successes.min(trials);
    let confidence = confidence.clamp(0.5, 0.999);
    let z = guidellm_scheduler::approx_t_ppf((1.0 + confidence) / 2.0, 1.0e9);
    let proportion = successes as f64 / trials as f64;
    let z2 = z * z;
    let denominator = 1.0 + z2 / trials as f64;
    let center = (proportion + z2 / (2.0 * trials as f64)) / denominator;
    let spread = z
        * (proportion * (1.0 - proportion) / trials as f64 + z2 / (4.0 * (trials as f64).powi(2)))
            .sqrt()
        / denominator;
    ((center - spread).max(0.0), (center + spread).min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// linspace drops the synchronous point the way the sweep profile does.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn sweep_linspace_skips_first_point() {
        let rates = linspace(1.0, 9.0, 5);
        let rest: Vec<f64> = rates.into_iter().skip(1).collect();
        assert_eq!(rest.len(), 4);
        assert!((rest[0] - 3.0).abs() < 1e-9);
        assert!((rest[3] - 9.0).abs() < 1e-9);
    }

    /// Pass, pass, fail bisects to the highest passing concurrency.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn goodput_doubles_then_bisects() {
        let mut next = advance_goodput(None, None, 1024, 0.1);
        assert!(next.is_none());
        next = advance_goodput(Some(4), None, 1024, 0.1);
        assert_eq!(next, Some(8));
        next = advance_goodput(Some(8), None, 1024, 0.1);
        assert_eq!(next, Some(16));
        next = advance_goodput(Some(8), Some(16), 1024, 0.1);
        assert_eq!(next, Some(12));
        next = advance_goodput(Some(8), Some(9), 1024, 0.1);
        assert!(next.is_none());
    }

    /// Knee runs one concurrent strategy per resolved initial point.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn knee_sweep_yields_resolved_initial_streams() {
        let profile: ProfileArgs =
            serde_json::from_str(r#"{"kind":"knee","initial_streams":[1,5,10,20,40]}"#).unwrap();
        let metrics = GenerativeMetrics::default();
        let mut driver = ProfileDriver::new(&profile, 42);
        let mut labels = Vec::new();
        while let Some(strategy) = driver.next_strategy(labels.len()) {
            labels.push(strategy.label());
            driver
                .observe(
                    StrategyStopReason::Completed,
                    &metrics,
                    None,
                    strategy.streams,
                )
                .unwrap();
        }
        assert_eq!(
            labels,
            vec![
                "concurrent@1",
                "concurrent@5",
                "concurrent@10",
                "concurrent@20",
                "concurrent@40",
            ]
        );
        let conclusion = driver.conclusion().expect("knee conclusion");
        assert_eq!(conclusion["kind"], "knee_detection");
    }

    /// The users profile fans out one users@N strategy per configured count.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn users_sweep_yields_one_strategy_per_count() {
        let profile = ProfileArgs::Users(guidellm_config::UsersProfileArgs {
            users: vec![2, 4, 8],
            warmup: Default::default(),
            cooldown: Default::default(),
            rampup_duration: None,
            min_prefetch: Default::default(),
        });
        let mut driver = ProfileDriver::new(&profile, 42);
        let mut labels = Vec::new();
        while let Some(strategy) = driver.next_strategy(labels.len()) {
            labels.push(strategy.label());
        }
        assert_eq!(labels, vec!["users@2", "users@4", "users@8"]);
    }
}
