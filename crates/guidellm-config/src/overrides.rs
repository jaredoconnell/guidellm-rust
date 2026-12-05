//! Override zip/merge matching Python `parse_overrides` / `resolve_to_single_benchmark`.

use serde_json::{Map, Value};
use thiserror::Error;

use crate::arg_string::{parse_arguments, parse_scalar, ArgStringParseError, ArgStringParser};
use crate::args::{BenchmarkArgs, ConstraintArgs, ConstraintValue, ProfileArgs};

/// Sentinel for blank override slots (empty comma fields).
pub const BLANK: &str = "__GUIDELLM_BLANK__";

#[derive(Debug, Error)]
pub enum OverrideError {
    #[error("{0}")]
    Message(String),
    /// A value fragment failed YAML/ArgString parsing (exit code 2).
    #[error(transparent)]
    Parse(#[from] ArgStringParseError),
}

/// Split a comma-separated override values string, preserving blanks.
pub fn parse_list(value: &str) -> Vec<String> {
    if !value.contains(',') {
        return vec![value.trim().to_string()];
    }
    value
        .split(',')
        .map(|item| {
            let stripped = item.trim();
            if stripped.is_empty() {
                BLANK.to_string()
            } else {
                stripped.to_string()
            }
        })
        .collect()
}

/// Convert override pairs into per-benchmark override dicts.
///
/// A blank entry, or a position past the end of a shorter list, reuses the last
/// value given for that override. Positions before an override's first value are
/// left unset. Matches upstream `overrides_to_benchmarks`.
pub fn overrides_to_benchmarks(overrides: &[(String, Vec<Value>)]) -> Vec<Map<String, Value>> {
    let len = overrides
        .iter()
        .map(|(_, values)| values.len())
        .max()
        .unwrap_or(0);
    let mut benchmarks: Vec<Map<String, Value>> = vec![Map::new(); len];
    for (name, values) in overrides {
        let mut last_value: Option<&Value> = None;
        for (index, benchmark) in benchmarks.iter_mut().enumerate() {
            if index < values.len() && values[index].as_str() != Some(BLANK) {
                last_value = Some(&values[index]);
            }
            if let Some(value) = last_value {
                benchmark.insert(name.clone(), value.clone());
            }
        }
    }
    benchmarks
}

/// Parse CLI `--override KEY VALUES` occurrences.
pub fn parse_overrides(
    pairs: &[(String, String)],
) -> Result<Vec<Map<String, Value>>, OverrideError> {
    let mut overrides: Vec<(String, Vec<Value>)> = Vec::new();
    for (k, v) in pairs {
        let values_list = parse_list(v);
        let mut parsed = Vec::new();
        for item in values_list {
            if item == BLANK {
                parsed.push(Value::String(BLANK.into()));
            } else {
                parsed.push(parse_arguments(&item).map_err(OverrideError::Parse)?);
            }
        }
        overrides.push((k.clone(), parsed));
    }
    Ok(overrides_to_benchmarks(&overrides))
}

/// Apply a path override map onto a JSON object representing BenchmarkArgs.
pub fn apply_override_map(
    base: &mut Map<String, Value>,
    overrides: &Map<String, Value>,
) -> Result<(), OverrideError> {
    let parser = ArgStringParser {
        allow_overwrite: true,
        ..Default::default()
    };
    for (path, value) in overrides {
        parser
            .set(base, path, value.clone())
            .map_err(|e| OverrideError::Message(e.to_string()))?;
    }
    Ok(())
}

/// Merge multiple BenchmarkArgs that differ only in streams/constraint lists.
pub fn resolve_to_single_benchmark(
    mut benchmarks: Vec<BenchmarkArgs>,
) -> Result<BenchmarkArgs, OverrideError> {
    if benchmarks.is_empty() {
        return Err(OverrideError::Message("no benchmarks to resolve".into()));
    }
    if benchmarks.len() == 1 {
        return Ok(benchmarks.remove(0));
    }

    let mut merged = benchmarks.remove(0);
    for other in benchmarks {
        // Merge streams
        match (&mut merged.profile.known, &other.profile.known) {
            (
                ProfileArgs::Concurrent {
                    streams: a,
                    warmup: w1,
                    cooldown: c1,
                    rampup_duration: r1,
                    min_prefetch: p1,
                },
                ProfileArgs::Concurrent {
                    streams: b,
                    warmup: w2,
                    cooldown: c2,
                    rampup_duration: r2,
                    min_prefetch: p2,
                },
            ) => {
                a.extend(b.iter().copied());
                if w1 != w2 || c1 != c2 || r1 != r2 || p1 != p2 {
                    return Err(OverrideError::Message(
                        "profile warmup/cooldown/rampup/min_prefetch must match across overrides"
                            .into(),
                    ));
                }
            }
            (ProfileArgs::Synchronous { .. }, ProfileArgs::Synchronous { .. }) => {}
            (ProfileArgs::Replay { .. }, ProfileArgs::Replay { .. }) => {}
            (ProfileArgs::Throughput { .. }, ProfileArgs::Throughput { .. }) => {}
            (ProfileArgs::Sweep { .. }, ProfileArgs::Sweep { .. }) => {}
            (ProfileArgs::Goodput { .. }, ProfileArgs::Goodput { .. }) => {}
            (ProfileArgs::Knee { .. }, ProfileArgs::Knee { .. }) => {}
            (ProfileArgs::Constant(a), ProfileArgs::Constant(b))
            | (ProfileArgs::Poisson(a), ProfileArgs::Poisson(b)) => {
                if a.warmup != b.warmup
                    || a.cooldown != b.cooldown
                    || a.rampup_duration != b.rampup_duration
                    || a.min_prefetch != b.min_prefetch
                {
                    return Err(OverrideError::Message(
                        "profile warmup/cooldown/rampup/min_prefetch must match across overrides"
                            .into(),
                    ));
                }
                // rate lists extend like concurrent streams
                a.rate.extend(b.rate.iter().copied());
            }
            (ProfileArgs::Users(a), ProfileArgs::Users(b)) => {
                if a.warmup != b.warmup
                    || a.cooldown != b.cooldown
                    || a.rampup_duration != b.rampup_duration
                    || a.min_prefetch != b.min_prefetch
                {
                    return Err(OverrideError::Message(
                        "profile warmup/cooldown/rampup/min_prefetch must match \
                         across overrides"
                            .into(),
                    ));
                }
                // users lists extend like concurrent streams
                a.users.extend(b.users.iter().copied());
            }
            _ => {
                return Err(OverrideError::Message(
                    "profile kind must match across overrides".into(),
                ));
            }
        }

        if merged.constraints.len() != other.constraints.len() {
            return Err(OverrideError::Message(
                "constraint list length must match across overrides".into(),
            ));
        }
        for (a, b) in merged.constraints.iter_mut().zip(other.constraints.iter()) {
            match (a, b) {
                (
                    ConstraintArgs::MaxDuration { seconds: sa, .. },
                    ConstraintArgs::MaxDuration { seconds: sb, .. },
                ) => extend_optional_constraint_value(sa, sb)?,
                (
                    ConstraintArgs::MaxRequests { count: ca, .. },
                    ConstraintArgs::MaxRequests { count: cb, .. },
                ) => extend_optional_constraint_value(ca, cb)?,
                (
                    ConstraintArgs::MinRequests { count: ca, .. },
                    ConstraintArgs::MinRequests { count: cb, .. },
                ) => extend_optional_constraint_value(ca, cb)?,
                (
                    ConstraintArgs::MaxErrors { count: ca, .. },
                    ConstraintArgs::MaxErrors { count: cb, .. },
                ) => extend_optional_constraint_value(ca, cb)?,
                (
                    ConstraintArgs::MaxErrorRate { rate: ra, .. },
                    ConstraintArgs::MaxErrorRate { rate: rb, .. },
                ) => extend_optional_constraint_value(ra, rb)?,
                (
                    ConstraintArgs::MaxGlobalErrorRate { rate: ra, .. },
                    ConstraintArgs::MaxGlobalErrorRate { rate: rb, .. },
                ) => extend_optional_constraint_value(ra, rb)?,
                (ConstraintArgs::OverSaturation { .. }, ConstraintArgs::OverSaturation { .. }) => {}
                _ => {
                    return Err(OverrideError::Message(
                        "constraint kinds must match across overrides".into(),
                    ));
                }
            }
        }
    }
    Ok(merged)
}

/// Helper: coerce streams field that may arrive as number or list.
pub fn coerce_streams(value: &Value) -> Result<Vec<u64>, OverrideError> {
    match value {
        Value::Number(n) => Ok(vec![n
            .as_u64()
            .ok_or_else(|| OverrideError::Message("streams must be integer".into()))?]),
        Value::Array(arr) => arr
            .iter()
            .map(|v| {
                v.as_u64().ok_or_else(|| {
                    OverrideError::Message("streams entries must be integers".into())
                })
            })
            .collect(),
        Value::String(s) => {
            if let Ok(v) = serde_json::from_str::<Value>(s) {
                coerce_streams(&v)
            } else {
                Ok(vec![parse_scalar(s).as_u64().ok_or_else(|| {
                    OverrideError::Message("invalid streams".into())
                })?])
            }
        }
        _ => Err(OverrideError::Message("invalid streams value".into())),
    }
}

/// Resolve the `index`-th value of a `u64` constraint (scalar or per-strategy list).
pub fn constraint_value_u64(v: &ConstraintValue<u64>, index: usize) -> u64 {
    v.at(index)
}

/// Resolve the `index`-th value of an `f64` constraint (scalar or per-strategy list).
pub fn constraint_value_f64(v: &ConstraintValue<f64>, index: usize) -> f64 {
    v.at(index)
}

/// Merge `src` into `dst` for [`resolve_to_single_benchmark`]: fills `dst` from
/// `src` if `dst` is unset, otherwise appends `src`'s values onto `dst`'s list.
fn extend_optional_constraint_value<T: Clone>(
    dst: &mut Option<ConstraintValue<T>>,
    src: &Option<ConstraintValue<T>>,
) -> Result<(), OverrideError> {
    match (dst.as_mut(), src.as_ref()) {
        (Some(a), Some(b)) => {
            a.extend_from(b);
            Ok(())
        }
        (None, Some(b)) => {
            *dst = Some(b.clone());
            Ok(())
        }
        (Some(_), None) => Ok(()),
        (None, None) => Ok(()),
    }
}
