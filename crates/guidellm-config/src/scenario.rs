//! Benchmark scenario load/merge.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::arg_string::{normalize_keys, parse_arguments, ArgStringParser};
use crate::args::BenchmarkArgs;
use crate::overrides::{apply_override_map, resolve_to_single_benchmark, OverrideError};

#[derive(Debug, Error)]
pub enum ScenarioError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("parse error: {0}")]
    Parse(String),
    /// Registry CLI value failed the kind check. Display is the full user message.
    #[error("{0}")]
    KindConfig(String),
    #[error("{0}")]
    Override(#[from] OverrideError),
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BenchmarkMetadata {
    #[serde(default)]
    pub labels: Map<String, Value>,
}

fn default_benchmarks() -> Vec<Value> {
    vec![Value::Null]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkScenario {
    #[serde(default)]
    pub metadata: BenchmarkMetadata,
    pub spec: BenchmarkArgs,
    /// Per-strategy override dicts. `[null]` means one run of `spec` unchanged.
    /// Kept after merging so a saved report still reloads in Python.
    #[serde(default = "default_benchmarks")]
    pub benchmarks: Vec<Value>,
}

impl BenchmarkScenario {
    pub fn from_spec(spec: BenchmarkArgs) -> Self {
        Self {
            metadata: BenchmarkMetadata::default(),
            spec,
            benchmarks: default_benchmarks(),
        }
    }

    pub fn load_file(path: &Path) -> Result<Self, ScenarioError> {
        let text = std::fs::read_to_string(path)?;
        let mut value: Value = if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e == "yaml" || e == "yml")
        {
            serde_yaml::from_str(&text).map_err(|e| ScenarioError::Parse(e.to_string()))?
        } else {
            serde_json::from_str(&text).map_err(|e| ScenarioError::Parse(e.to_string()))?
        };
        normalize_keys(&mut value);
        serde_json::from_value(value).map_err(|e| ScenarioError::Parse(e.to_string()))
    }

    /// Merge CLI-provided JSON fragments onto a base scenario.
    pub fn merge_cli(
        base: Option<Self>,
        cli_fields: Map<String, Value>,
        override_maps: Vec<Map<String, Value>>,
    ) -> Result<Self, ScenarioError> {
        let mut root = if let Some(base) = base {
            serde_json::to_value(base).map_err(|e| ScenarioError::Parse(e.to_string()))?
        } else {
            Value::Object(Map::new())
        };
        let root_obj = root
            .as_object_mut()
            .ok_or_else(|| ScenarioError::Parse("scenario root must be an object".into()))?;
        if !root_obj.contains_key("spec") {
            root_obj.insert("spec".into(), Value::Object(Map::new()));
        }
        let spec = root_obj
            .get_mut("spec")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| ScenarioError::Parse("scenario spec must be an object".into()))?;

        // CLI fields are already under their BenchmarkArgs names.
        for (k, v) in cli_fields {
            spec.insert(k, v);
        }

        if override_maps.is_empty() {
            normalize_keys(&mut root);
            let mut scenario: BenchmarkScenario =
                serde_json::from_value(root).map_err(|e| ScenarioError::Parse(e.to_string()))?;
            if scenario.benchmarks.is_empty() {
                scenario.benchmarks = default_benchmarks();
            }
            scenario.spec.validate().map_err(ScenarioError::Parse)?;
            return Ok(scenario);
        }

        let mut benchmarks = Vec::new();
        for ov in &override_maps {
            let mut copy = root.clone();
            let spec = copy
                .as_object_mut()
                .and_then(|obj| obj.get_mut("spec"))
                .and_then(Value::as_object_mut)
                .ok_or_else(|| ScenarioError::Parse("scenario spec must be an object".into()))?;
            apply_override_map(spec, ov)?;
            normalize_keys(&mut copy);
            let scenario: BenchmarkScenario =
                serde_json::from_value(copy).map_err(|e| ScenarioError::Parse(e.to_string()))?;
            benchmarks.push(scenario.spec);
        }
        let merged = resolve_to_single_benchmark(benchmarks)?;
        merged.validate().map_err(ScenarioError::Parse)?;
        let mut scenario = BenchmarkScenario::from_spec(merged);
        scenario.benchmarks = override_maps
            .into_iter()
            .map(|map| {
                if map.is_empty() {
                    Value::Null
                } else {
                    Value::Object(map)
                }
            })
            .collect();
        if scenario.benchmarks.is_empty() {
            scenario.benchmarks = default_benchmarks();
        }
        Ok(scenario)
    }
}

/// Parse a CLI option into a JSON value and insert under `field`.
pub fn cli_field(field: &str, raw: &str) -> Result<(String, Value), ScenarioError> {
    let mut v = parse_arguments(raw).map_err(|e| ScenarioError::Parse(e.to_string()))?;
    normalize_keys(&mut v);
    // Ensure kind-tagged objects used as lists stay objects.
    Ok((field.to_string(), v))
}

/// Parse repeatable CLI options into a JSON array field.
pub fn cli_field_list(field: &str, raws: &[String]) -> Result<(String, Value), ScenarioError> {
    let mut arr = Vec::new();
    for raw in raws {
        let mut v = parse_arguments(raw).map_err(|e| ScenarioError::Parse(e.to_string()))?;
        normalize_keys(&mut v);
        arr.push(v);
    }
    Ok((field.to_string(), Value::Array(arr)))
}

/// Deep-merge helper used when applying scenario + CLI without full re-serialize.
pub fn deep_merge(base: &mut Map<String, Value>, overlay: &Map<String, Value>) {
    let parser = ArgStringParser {
        allow_overwrite: true,
        ..Default::default()
    };
    for (k, v) in overlay {
        let _ = parser.set(base, k, v.clone());
    }
}
