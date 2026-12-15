//! Throughput-knee fit and one-shot adaptive concurrency grid.
//!
//! Port of the analysis in GuideLLM PR 1199 (not yet on Python main).

use serde_json::{json, Value};

const MIN_POINTS: usize = 5;
const MAX_TAIL_SLOPE_RATIO: f64 = 0.25;
const MIN_FIT_IMPROVEMENT: f64 = 0.50;
const MIN_THROUGHPUT_FRACTION: f64 = 0.85;
const FIT_EPSILON: f64 = 1e-12;

type FitCandidate = (f64, usize, f64, f64, f64, f64, f64, f64, f64);

#[derive(Clone, Debug)]
pub struct KneeSample {
    pub concurrency: f64,
    pub output_tokens_per_second: Option<f64>,
    pub saturation: Option<Value>,
}

/// Analyze a set of concurrency/throughput samples for a throughput "knee"
/// (via piecewise-linear fit) and an independent over-saturation-detector
/// boundary, then reconcile the two into one assessment.
pub fn analyze_knee(samples: &[KneeSample]) -> Value {
    let (xs, ys) = prepare(samples);
    let throughput = find_knee(&xs, &ys);
    let saturation = saturation_boundary(samples);
    let assessment = assess(&throughput, &saturation);
    json!({
        "throughput": throughput,
        "saturation": saturation,
        "assessment": assessment,
    })
}

/// Decide which additional concurrency points to probe for an adaptive knee
/// search, centered on the knee analysis's refinement region and skipping
/// values already measured.
pub fn adaptive_plan(
    analysis: &Value,
    measured: &[u64],
    points_each_side: u32,
    max_step: u32,
) -> Value {
    let status = analysis
        .pointer("/assessment/status")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if status == "disagreement" || status == "no_saturation" {
        return json!({
            "status": "skipped",
            "reason": format!(
                "Cannot safely select adaptive concurrencies: {}",
                analysis.pointer("/assessment/reason").and_then(|v| v.as_str()).unwrap_or("")
            ),
            "concurrencies": [],
        });
    }
    let center = adaptive_center(analysis);
    let Some(center) = center else {
        return json!({
            "status": "skipped",
            "reason": "The saturation assessment did not provide a refinement center",
            "concurrencies": [],
        });
    };
    let (anchor, step, candidates) = adaptive_grid(center, points_each_side, max_step);
    let measured: std::collections::HashSet<u64> = measured.iter().copied().collect();
    let (excluded, concurrencies): (Vec<u64>, Vec<u64>) = candidates
        .iter()
        .copied()
        .partition(|c| measured.contains(c));
    if concurrencies.is_empty() {
        return json!({
            "status": "skipped",
            "reason": "All adaptive candidate concurrencies were already measured",
            "concurrencies": [],
            "selection_center": center,
            "anchor": anchor,
            "step": step,
            "candidate_concurrencies": candidates,
            "excluded_concurrencies": excluded,
        });
    }
    json!({
        "status": "ready",
        "reason": "Selected unmeasured concurrencies around the saturation region",
        "concurrencies": concurrencies,
        "selection_center": center,
        "anchor": anchor,
        "step": step,
        "candidate_concurrencies": candidates,
        "excluded_concurrencies": excluded,
    })
}

/// Average duplicate-concurrency samples and sort by concurrency, discarding
/// invalid (non-positive concurrency or non-finite/negative throughput) points.
fn prepare(samples: &[KneeSample]) -> (Vec<f64>, Vec<f64>) {
    let mut by: std::collections::BTreeMap<i64, Vec<f64>> = std::collections::BTreeMap::new();
    for sample in samples {
        let Some(tp) = sample.output_tokens_per_second else {
            continue;
        };
        if sample.concurrency <= 0.0 || !tp.is_finite() || tp < 0.0 {
            continue;
        }
        let key = (sample.concurrency * 1_000_000.0).round() as i64;
        by.entry(key).or_default().push(tp);
    }
    let xs = by
        .keys()
        .map(|k| *k as f64 / 1_000_000.0)
        .collect::<Vec<_>>();
    let ys = by
        .values()
        .map(|v| v.iter().sum::<f64>() / v.len() as f64)
        .collect::<Vec<_>>();
    (xs, ys)
}

/// Ordinary least-squares line fit; returns `(intercept, slope, sum_sq_error)`.
fn line_fit(xs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    let n = xs.len() as f64;
    let x_mean = xs.iter().sum::<f64>() / n;
    let y_mean = ys.iter().sum::<f64>() / n;
    let denom: f64 = xs.iter().map(|x| (x - x_mean).powi(2)).sum();
    let numer: f64 = xs
        .iter()
        .zip(ys)
        .map(|(x, y)| (x - x_mean) * (y - y_mean))
        .sum();
    let slope = if denom == 0.0 { 0.0 } else { numer / denom };
    let intercept = y_mean - slope * x_mean;
    let error = xs
        .iter()
        .zip(ys)
        .map(|(x, y)| {
            let pred = intercept + slope * x;
            (y - pred).powi(2)
        })
        .sum();
    (intercept, slope, error)
}

/// Fit a two-segment (rising then flat) piecewise-linear model to normalized
/// throughput data by trying every valid breakpoint and keeping the one with
/// lowest total fit error that also passes the saturation thresholds
/// (tail/pre slope ratio, fit improvement over a single line, throughput
/// fraction of the observed max). Returns a `no_knee` result if none qualify.
fn find_knee(xs: &[f64], ys: &[f64]) -> Value {
    if xs.len() < MIN_POINTS {
        return json!({
            "status": "no_knee",
            "reason": format!("Need at least {MIN_POINTS} distinct concurrency points; found {}", xs.len()),
        });
    }
    let x_min = xs[0];
    let Some(x_max) = xs.last().copied() else {
        return json!({"status": "no_knee", "reason": "No concurrency points"});
    };
    let y_min = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if x_max == x_min || y_max == y_min {
        return json!({"status": "no_knee", "reason": "The throughput curve has no usable range"});
    }
    let nxs: Vec<f64> = xs.iter().map(|x| (x - x_min) / (x_max - x_min)).collect();
    let nys: Vec<f64> = ys.iter().map(|y| (y - y_min) / (y_max - y_min)).collect();
    let (_, _, single) = line_fit(&nxs, &nys);
    if single <= FIT_EPSILON {
        return json!({"status": "no_knee", "reason": "The throughput curve is approximately linear"});
    }
    // Leave at least one sample on each side of the breakpoint. With exactly
    // MIN_POINTS, the last usable breakpoint is the final index.
    let stop = if nxs.len() == MIN_POINTS {
        nxs.len() - 1
    } else {
        nxs.len() - 2
    };
    let mut best: Option<FitCandidate> = None;
    for index in 2..stop {
        let (pre_i, pre_s, pre_e) = line_fit(&nxs[..=index], &nys[..=index]);
        let (tail_i, tail_s, tail_e) = line_fit(&nxs[index..], &nys[index..]);
        if pre_s <= 0.0 {
            continue;
        }
        let total = pre_e + tail_e;
        let ratio = tail_s / pre_s;
        let improvement = 1.0 - total / single;
        let fraction = if y_max > 0.0 { ys[index] / y_max } else { 0.0 };
        if ratio > MAX_TAIL_SLOPE_RATIO
            || improvement < MIN_FIT_IMPROVEMENT
            || fraction < MIN_THROUGHPUT_FRACTION
        {
            continue;
        }
        let cand = (
            total,
            index,
            pre_i,
            pre_s,
            tail_i,
            tail_s,
            ratio,
            improvement,
            fraction,
        );
        if best.as_ref().is_none_or(|b| cand.0 < b.0) {
            best = Some(cand);
        }
    }
    let Some((_, index, pre_i, pre_s, tail_i, tail_s, ratio, improvement, fraction)) = best else {
        return json!({
            "status": "no_knee",
            "reason": "No breakpoint satisfied the saturation thresholds",
        });
    };
    let delta = pre_s - tail_s;
    let mut knee_n = if delta.abs() > FIT_EPSILON {
        (tail_i - pre_i) / delta
    } else {
        nxs[index]
    };
    // Clamp a noisy line intersection to the neighboring samples so the knee
    // cannot drift outside the observed grid.
    if !(nxs[index - 1] <= knee_n && knee_n <= nxs[index + 1]) {
        knee_n = nxs[index];
    }
    let knee = x_min + knee_n * (x_max - x_min);
    let eps = (x_max - x_min) * 1e-9;
    let saturation = xs
        .iter()
        .copied()
        .find(|x| *x >= knee - eps)
        .unwrap_or(x_max);
    json!({
        "status": "ok",
        "reason": "A rising segment followed by a substantially flatter tail was detected",
        "knee": knee,
        "saturation_concurrency": saturation,
        "breakpoint_concurrency": xs[index],
        "pre_slope": pre_s,
        "tail_slope": tail_s,
        "slope_ratio": ratio,
        "fit_improvement": improvement,
        "throughput_fraction": fraction,
    })
}

/// Summarize the over-saturation detector's verdicts across concurrencies:
/// the first concurrency it flagged as over-saturated, the highest safe
/// concurrency below it, and whether its verdicts were monotonic (safe below,
/// over-saturated above — any safe verdict above the first flagged point is
/// `inconsistent`).
fn saturation_boundary(samples: &[KneeSample]) -> Value {
    let mut points = Vec::new();
    for sample in samples {
        let flag = sample
            .saturation
            .as_ref()
            .and_then(|v| v.get("is_over_saturated"))
            .and_then(|v| v.as_bool());
        points.push((sample.concurrency, flag));
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    let available: Vec<_> = points.iter().filter(|p| p.1.is_some()).copied().collect();
    if available.is_empty() {
        return json!({
            "status": "unavailable",
            "reason": "The benchmarks contain no over-saturation detector metadata",
        });
    }
    let over: Vec<f64> = available
        .iter()
        .filter(|p| p.1 == Some(true))
        .map(|p| p.0)
        .collect();
    if over.is_empty() {
        return json!({
            "status": "not_detected",
            "reason": "The detector did not report over-saturation at any concurrency",
        });
    }
    let first = over[0];
    let safe_before: Vec<f64> = available
        .iter()
        .filter(|p| p.1 == Some(false) && p.0 < first)
        .map(|p| p.0)
        .collect();
    let previous = safe_before
        .iter()
        .copied()
        .fold(None, |acc, v| Some(acc.map(|a: f64| a.max(v)).unwrap_or(v)));
    let safe_after = available.iter().any(|p| p.1 == Some(false) && p.0 > first);
    if safe_after {
        return json!({
            "status": "inconsistent",
            "reason": "The detector reported a safe concurrency above its first over-saturated concurrency",
            "previous_safe_concurrency": previous,
            "first_oversaturated_concurrency": first,
        });
    }
    json!({
        "status": "detected",
        "reason": "The detector reported an over-saturated concurrency",
        "previous_safe_concurrency": previous,
        "first_oversaturated_concurrency": first,
    })
}

/// Reconcile the throughput-knee fit and the saturation-detector boundary
/// into one verdict: `corroborated`/`compatible` when they agree, `disagreement`
/// when the detector contradicts the knee, or a fallback to whichever signal
/// is available when the other found nothing.
fn assess(throughput: &Value, saturation: &Value) -> Value {
    let sat = saturation
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let tp = throughput
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if sat == "inconsistent" {
        return json!({
            "status": "disagreement",
            "reason": "Over-saturation states are not monotonic across concurrency",
        });
    }
    if tp == "ok" {
        let knee = throughput
            .get("knee")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        if sat != "detected" {
            return json!({
                "status": "throughput_only",
                "reason": "Throughput saturated without an over-saturation boundary",
                "selection_center": knee,
            });
        }
        let first = saturation
            .get("first_oversaturated_concurrency")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::MAX);
        if first < knee {
            return json!({
                "status": "disagreement",
                "reason": "The detector reported over-saturation below the throughput knee",
            });
        }
        let previous = saturation
            .get("previous_safe_concurrency")
            .and_then(|v| v.as_f64());
        if previous.is_some_and(|p| p <= knee) {
            return json!({
                "status": "corroborated",
                "reason": "The throughput knee falls inside the safe-to-overloaded bracket",
                "selection_center": knee,
                "refinement_lower": previous,
                "refinement_upper": first,
            });
        }
        return json!({
            "status": "compatible",
            "reason": "Over-saturation occurs above the throughput knee",
            "selection_center": knee,
            "refinement_upper": first,
        });
    }
    if sat == "detected" {
        return json!({
            "status": "oversaturation_boundary",
            "reason": "No throughput knee was found; refine the detector boundary instead",
            "refinement_lower": saturation.get("previous_safe_concurrency"),
            "refinement_upper": saturation.get("first_oversaturated_concurrency"),
        });
    }
    json!({
        "status": "no_saturation",
        "reason": "Neither detector found saturation in the measured range",
    })
}

/// Pick the concurrency to center the adaptive probe grid on, preferring the
/// assessment's explicit `selection_center`, else the midpoint (or single
/// bound) of its refinement range.
fn adaptive_center(analysis: &Value) -> Option<f64> {
    if let Some(c) = analysis
        .pointer("/assessment/selection_center")
        .and_then(|v| v.as_f64())
    {
        return Some(c);
    }
    let lower = analysis
        .pointer("/assessment/refinement_lower")
        .and_then(|v| v.as_f64());
    let upper = analysis
        .pointer("/assessment/refinement_upper")
        .and_then(|v| v.as_f64());
    match (lower, upper) {
        (Some(l), Some(u)) => Some((l + u) / 2.0),
        (None, Some(u)) => Some(u),
        (Some(l), None) => Some(l),
        _ => None,
    }
}

/// Build a symmetric integer concurrency grid around `center`: picks the
/// largest step (up to `max_step`) that still leaves `points_each_side`
/// points on the low side above zero, snaps `center` to the nearest multiple
/// of that step, then lays out `points_each_side` points on each side.
pub fn adaptive_grid(center: f64, points_each_side: u32, max_step: u32) -> (u64, u64, Vec<u64>) {
    let mut step = 1u64;
    let mut anchor = (center + 0.5).floor().max(1.0) as u64;
    for candidate in (1..=max_step).rev() {
        let candidate = candidate as u64;
        let candidate_anchor = ((center / candidate as f64) + 0.5).floor() as u64 * candidate;
        let candidate_anchor = candidate_anchor.max(candidate);
        step = candidate;
        anchor = candidate_anchor;
        if anchor as i64 - (points_each_side as i64) * candidate as i64 > 0 {
            break;
        }
    }
    let mut candidates = Vec::new();
    let side = points_each_side as i64;
    let step_i = step as i64;
    let anchor_i = anchor as i64;
    for offset in -side..=side {
        let value = anchor_i + offset * step_i;
        if value > 0 {
            candidates.push(value as u64);
        }
    }
    candidates.sort_unstable();
    candidates.dedup();
    (anchor, step, candidates)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fewer than five points cannot fit a knee.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn too_few_points_is_no_knee() {
        let samples = (1..4)
            .map(|c| KneeSample {
                concurrency: c as f64,
                output_tokens_per_second: Some(c as f64 * 10.0),
                saturation: None,
            })
            .collect::<Vec<_>>();
        let result = analyze_knee(&samples);
        assert_eq!(
            result
                .pointer("/throughput/status")
                .and_then(|v| v.as_str()),
            Some("no_knee")
        );
    }

    /// A rising curve that flattens produces a knee near the breakpoint.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn rising_then_flat_detects_knee() {
        let points = [
            (1.0, 10.0),
            (2.0, 20.0),
            (4.0, 40.0),
            (8.0, 70.0),
            (16.0, 72.0),
            (32.0, 73.0),
        ];
        let samples = points
            .into_iter()
            .map(|(c, t)| KneeSample {
                concurrency: c,
                output_tokens_per_second: Some(t),
                saturation: None,
            })
            .collect::<Vec<_>>();
        let result = analyze_knee(&samples);
        assert_eq!(
            result
                .pointer("/throughput/status")
                .and_then(|v| v.as_str()),
            Some("ok")
        );
        let knee = result
            .pointer("/throughput/knee")
            .and_then(|v| v.as_f64())
            .unwrap();
        assert!(knee > 4.0 && knee < 16.0, "knee={knee}");
    }

    /// Documented grid: center 19.97, five points each side, max step 3.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn adaptive_grid_matches_documented_example() {
        let (anchor, step, candidates) = adaptive_grid(19.97, 5, 3);
        assert_eq!(anchor, 21);
        assert_eq!(step, 3);
        assert_eq!(candidates, vec![6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36]);
    }
}
