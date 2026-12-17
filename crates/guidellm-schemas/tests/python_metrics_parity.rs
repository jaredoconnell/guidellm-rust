//! Compare Rust distribution math against the Python GuideLLM package when the
//! sibling checkout is available.

use std::path::Path;
use std::process::Command;

use guidellm_schemas::PyDistribution;
use serde_json::Value;

const VALUES: [f64; 5] = [1.0, 2.0, 2.0, 5.0, 9.0];
const EVENTS: [(f64, f64); 2] = [(1.0, 1.0), (3.0, 1.0)];
const START: f64 = 0.0;
const END: f64 = 4.0;

fn python_path() -> Option<std::path::PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../guidellm/.venv/bin/python");
    path.is_file().then_some(path)
}

fn summary_keys() -> &'static [&'static str] {
    &[
        "mean",
        "median",
        "mode",
        "variance",
        "std_dev",
        "min",
        "max",
        "count",
        "total_sum",
    ]
}

fn percentile_keys() -> &'static [&'static str] {
    &[
        "p001", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "p999",
    ]
}

fn assert_distribution_matches(rust: &PyDistribution, python: &Value, label: &str) {
    let rust = serde_json::to_value(rust).expect("serialize Rust distribution");
    for key in summary_keys() {
        let expected = python[key].as_f64().expect("python numeric field");
        let actual = rust[key].as_f64().expect("rust numeric field");
        assert!(
            (expected - actual).abs() < 1e-9,
            "{label}.{key}: python {expected}, rust {actual}"
        );
    }
    for key in percentile_keys() {
        let expected = python["percentiles"][key]
            .as_f64()
            .expect("python percentile");
        let actual = rust["percentiles"][key].as_f64().expect("rust percentile");
        assert!(
            (expected - actual).abs() < 1e-9,
            "{label}.percentiles.{key}: python {expected}, rust {actual}"
        );
    }
}

/// Raw-sample and rate distributions match Python field by field.
///
/// ## WRITTEN BY AI ##
#[test]
fn rust_distributions_match_python() {
    let Some(python) = python_path() else {
        return;
    };
    let script = r#"
import json, sys
from guidellm.schemas.base.statistics import DistributionSummary

values = json.loads(sys.argv[1])
events = [tuple(item) for item in json.loads(sys.argv[2])]
start = float(sys.argv[3])
end = float(sys.argv[4])
values_dist = DistributionSummary.from_values(values)
rate_dist = DistributionSummary.rate_distribution_from_timings(
    events, start_time=start, end_time=end
)
print(json.dumps({
    "values": values_dist.model_dump(mode="json"),
    "rate": rate_dist.model_dump(mode="json"),
}))
"#;
    let output = Command::new(python)
        .args([
            "-c",
            script,
            &serde_json::to_string(&VALUES).expect("serialize values"),
            &serde_json::to_string(&EVENTS).expect("serialize events"),
            &START.to_string(),
            &END.to_string(),
        ])
        .output()
        .expect("run Python GuideLLM");
    assert!(
        output.status.success(),
        "python failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let python: Value = serde_json::from_slice(&output.stdout).expect("parse Python distributions");

    let values = PyDistribution::from_samples(&VALUES, None);
    assert_distribution_matches(&values, &python["values"], "values");

    let rate = PyDistribution::from_rate_timings(&EVENTS, START, END);
    assert_distribution_matches(&rate, &python["rate"], "rate");
    assert_eq!(
        rate.count,
        python["rate"]["count"].as_u64().expect("rate count"),
        "rate observation count"
    );
    // Guard against silently matching an empty distribution.
    assert!(rate.count > 0);
}

/// Mean confidence intervals match Python for samples of two through ten.
///
/// ## WRITTEN BY AI ##
#[test]
fn rust_mean_confidence_intervals_match_python() {
    let Some(python) = python_path() else {
        return;
    };
    let script = r#"
import json
from guidellm.schemas.base.statistics import DistributionSummary, SampleUncertainty

results = []
for n in range(2, 11):
    values = [float(i) for i in range(1, n + 1)]
    summary = DistributionSummary.from_values(
        values, uncertainty=SampleUncertainty(confidence=0.95)
    )
    results.append({
        "n": n,
        "lower": summary.mean_ci.lower,
        "upper": summary.mean_ci.upper,
    })
print(json.dumps(results))
"#;
    let output = Command::new(python)
        .args(["-c", script])
        .output()
        .expect("run Python GuideLLM");
    assert!(
        output.status.success(),
        "python failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let python: Value = serde_json::from_slice(&output.stdout).expect("parse Python intervals");
    let python = python.as_array().expect("interval array");
    assert_eq!(python.len(), 9, "one interval per sample size");

    for entry in python {
        let count = entry["n"].as_u64().expect("sample count") as usize;
        let expected_lower = entry["lower"].as_f64().expect("lower bound");
        let expected_upper = entry["upper"].as_f64().expect("upper bound");

        let values: Vec<f64> = (1..=count).map(|value| value as f64).collect();
        let distribution = PyDistribution::from_samples(&values, Some(0.95));
        let interval = distribution.mean_ci.expect("Rust mean interval");
        assert!(
            (interval.lower - expected_lower).abs() < 1e-9,
            "n = {count}: lower python {expected_lower}, rust {}",
            interval.lower
        );
        assert!(
            (interval.upper - expected_upper).abs() < 1e-9,
            "n = {count}: upper python {expected_upper}, rust {}",
            interval.upper
        );
    }
}
