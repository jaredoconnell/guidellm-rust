//! Profile strategy sequences: static lists, sweep, goodput search, and knee.

use guidellm_config::{ProfileArgs, SweepStrategyType};
use guidellm_scheduler::{ArrivalPlan, StrategyConfig, StrategyStopReason};
use guidellm_schemas::GenerativeMetrics;
use serde_json::{json, Value};

use crate::knee::{self, KneeSample};

pub struct ProfileDriver {
    profile: ProfileArgs,
    seed: u64,
    state: State,
}

enum State {
    Static { next: usize, stopped: bool },
    Sweep(SweepState),
    Goodput(GoodputState),
    Knee(KneeState),
}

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

struct GoodputState {
    next: Option<u64>,
    probes: Vec<Value>,
    best: Option<u64>,
    worst: Option<u64>,
    stop_reason: Option<String>,
    done: u32,
}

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
            ProfileArgs::Knee { streams, .. } => State::Knee(KneeState {
                queue: streams.clone(),
                initial_len: streams.len(),
                ran: 0,
                samples: Vec::new(),
                initial: None,
                plan: None,
                finished: false,
            }),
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

fn retarget(mut strategy: StrategyConfig, index: usize) -> StrategyConfig {
    strategy.strategy_index = index;
    strategy
}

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
        arrival: ArrivalPlan::ClosedLoop {
            permits: Some(streams),
            rampup_duration: rampup,
        },
    }
}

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

fn knee_observe(
    profile: &ProfileArgs,
    knee: &mut KneeState,
    metrics: &GenerativeMetrics,
    streams: u64,
    saturation: Option<Value>,
    aborted: bool,
) {
    let ProfileArgs::Knee {
        adaptive,
        points_each_side,
        max_step,
        ..
    } = profile
    else {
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
        } else if !adaptive {
            json!({
                "status": "skipped",
                "reason": "Adaptive refinement is disabled",
                "concurrencies": [],
            })
        } else {
            knee::adaptive_plan(&analysis, &measured, *points_each_side, *max_step)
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
}
