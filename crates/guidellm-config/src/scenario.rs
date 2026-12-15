//! Benchmark scenario load/merge.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;

use crate::arg_string::{normalize_keys, parse_arguments, ArgStringParser};
use crate::args::BenchmarkArgs;
use crate::overrides::{apply_override_map, resolve_to_single_benchmark, OverrideError, BLANK};

#[derive(Debug, Error)]
pub enum ScenarioError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// A value could not be parsed as YAML/JSON/ArgString (exit code 2).
    #[error("parse error: {0}")]
    Parse(String),
    /// A scenario path or document was structurally invalid (exit code 1).
    #[error("{0}")]
    Config(String),
    /// A parsed scenario failed schema validation (exit code 1).
    #[error("{0}")]
    Validation(String),
    /// Registry CLI value failed the kind check. Display is the full user message.
    #[error("{0}")]
    KindConfig(String),
    #[error("{0}")]
    Override(#[from] OverrideError),
}

impl ScenarioError {
    /// Whether this is a value-parse failure (upstream Click `BadParameter`,
    /// exit code 2) rather than a config/validation failure.
    pub fn is_parse_failure(&self) -> bool {
        matches!(
            self,
            ScenarioError::Parse(_) | ScenarioError::Override(OverrideError::Parse(_))
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BenchmarkMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub includes: Option<Vec<Value>>,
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
        let value = load_scenario_value(path)?;
        serde_json::from_value(value).map_err(|e| ScenarioError::Validation(e.to_string()))
    }

    /// Merge CLI-provided JSON fragments onto a base scenario.
    ///
    /// Retained as the low-level entry point used by tests; `build_run_scenario`
    /// constructs [`ScenarioInput`] directly so labels and stacked files are
    /// handled in one place.
    pub fn merge_cli(
        base: Option<Self>,
        cli_fields: Map<String, Value>,
        override_maps: Vec<Map<String, Value>>,
    ) -> Result<Self, ScenarioError> {
        let config = match base {
            Some(base) => {
                Some(serde_json::to_value(base).map_err(|e| ScenarioError::Parse(e.to_string()))?)
            }
            None => None,
        };
        let benchmarks = if override_maps.is_empty() {
            None
        } else {
            Some(override_maps.iter().cloned().map(Value::Object).collect())
        };
        create_scenario(
            ScenarioInput {
                config,
                cli_fields,
                benchmarks,
                labels: Map::new(),
            },
            override_maps,
        )
    }
}

/// Merge configuration values, replacing incompatible registry objects.
///
/// Mirrors upstream `_merge_config_values`: non-dicts (lists/scalars) replace
/// wholesale; two dicts with different `kind` discriminators replace wholesale;
/// otherwise keys merge recursively. `BLANK` sentinels are skipped at every
/// depth.
pub fn merge_config_values(base: Value, overlay: &Value) -> Value {
    let Value::Object(overlay_map) = overlay else {
        return overlay.clone();
    };
    let Value::Object(mut base_map) = base else {
        return overlay.clone();
    };
    if let (Some(base_kind), Some(overlay_kind)) = (base_map.get("kind"), overlay_map.get("kind")) {
        if base_kind != overlay_kind {
            return overlay.clone();
        }
    }
    for (key, value) in overlay_map {
        if value.as_str() == Some(BLANK) {
            continue;
        }
        match base_map.remove(key) {
            Some(base_value) => {
                base_map.insert(key.clone(), merge_config_values(base_value, value));
            }
            None => {
                base_map.insert(key.clone(), value.clone());
            }
        }
    }
    Value::Object(base_map)
}

/// Resolve a scenario file path. Builtin scenario names are not supported by
/// this port; a non-existent name errors like upstream's lookup miss.
pub fn resolve_scenario_path(scenario: &Path) -> Result<PathBuf, ScenarioError> {
    if scenario.exists() && scenario.is_file() {
        Ok(scenario.to_path_buf())
    } else {
        Err(ScenarioError::Config(format!(
            "Scenario '{}' not found.",
            scenario.display()
        )))
    }
}

/// Load one scenario file, unwrapping a report's top-level `config` document.
pub fn load_scenario_value(path: &Path) -> Result<Value, ScenarioError> {
    let text = std::fs::read_to_string(path)?;
    let extension = path.extension().and_then(|e| e.to_str());
    let mut value: Value = match extension {
        Some("json") => {
            serde_json::from_str(&text).map_err(|e| ScenarioError::Parse(e.to_string()))?
        }
        Some("yaml") | Some("yml") => {
            serde_yaml::from_str(&text).map_err(|e| ScenarioError::Parse(e.to_string()))?
        }
        other => {
            let suffix = other.map(|ext| format!(".{ext}")).unwrap_or_default();
            return Err(ScenarioError::Config(format!(
                "Unsupported scenario file format: {suffix}"
            )));
        }
    };

    let object = value.as_object().ok_or_else(|| {
        ScenarioError::Config(format!(
            "Scenario '{}' must contain a mapping.",
            path.display()
        ))
    })?;
    if let Some(config) = object.get("config") {
        if !config.is_object() {
            return Err(ScenarioError::Config(format!(
                "Scenario report '{}' has an invalid 'config'.",
                path.display()
            )));
        }
        value = config.clone();
    }
    normalize_keys(&mut value);
    Ok(value)
}

/// Load and merge scenario files left-to-right, aggregating `metadata.includes`.
pub fn merge_scenario_files(files: &[PathBuf]) -> Result<Value, ScenarioError> {
    let mut merged = Value::Object(Map::new());
    let mut includes: Vec<Value> = Vec::new();
    for file in files {
        let path = resolve_scenario_path(file)?;
        let value = load_scenario_value(&path)?;
        let metadata = value
            .get("metadata")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_string();
        if let Value::Object(meta) = &metadata {
            if let Some(config_files) = meta.get("config_files").and_then(Value::as_array) {
                includes.extend(config_files.iter().cloned());
            } else {
                includes.push(json!({"scenario": name, "metadata": metadata}));
            }
        } else {
            includes.push(json!({"scenario": name, "metadata": metadata}));
        }
        merged = merge_config_values(merged, &value);
    }
    if let Some(object) = merged.as_object_mut() {
        if object.get("metadata").is_some_and(Value::is_object) {
            object.insert("metadata".into(), json!({"includes": includes}));
        }
    }
    Ok(merged)
}

/// Inputs to scenario construction: merged file config plus explicit CLI values.
#[derive(Debug, Clone, Default)]
pub struct ScenarioInput {
    /// Merged `--config` files (already unwrapped/normalized).
    pub config: Option<Value>,
    /// Explicitly-set CLI spec fields (under `BenchmarkArgs` names).
    pub cli_fields: Map<String, Value>,
    /// Per-strategy override documents (only when `--override` was used).
    pub benchmarks: Option<Vec<Value>>,
    /// CLI `--label key=value` metadata.
    pub labels: Map<String, Value>,
}

/// Merge scenario files with CLI values using [`merge_config_values`], and fold
/// a non-empty first benchmark into `spec` (upstream `insert_first_benchmark`).
///
/// Precedence, lowest to highest:
/// 1. `--config` files (later files win over earlier ones),
/// 2. explicitly supplied CLI fields,
/// 3. `benchmarks[0]`, applied onto `spec` after the merge.
///
/// Remaining benchmark entries are per-strategy overrides and are applied later
/// by [`create_scenario`], one clone of the merged root per strategy.
pub fn merge_inputs(input: &ScenarioInput) -> Result<Value, ScenarioError> {
    let mut kwargs = Map::new();
    if !input.cli_fields.is_empty() {
        kwargs.insert("spec".into(), Value::Object(input.cli_fields.clone()));
    }
    if let Some(benchmarks) = &input.benchmarks {
        kwargs.insert("benchmarks".into(), Value::Array(benchmarks.clone()));
    }
    if !input.labels.is_empty() {
        kwargs.insert("metadata".into(), json!({"labels": input.labels}));
    }

    let base = match &input.config {
        Some(config) => config.clone(),
        None => Value::Object(Map::new()),
    };
    if !base.is_object() {
        return Err(ScenarioError::Config(
            "scenario root must be an object".into(),
        ));
    }
    let mut merged = merge_config_values(base, &Value::Object(kwargs));
    apply_first_benchmark(&mut merged)?;
    Ok(merged)
}

/// Apply `benchmarks[0]` onto `spec` when it is a non-empty mapping.
fn apply_first_benchmark(root: &mut Value) -> Result<(), ScenarioError> {
    let first = match root
        .get("benchmarks")
        .and_then(Value::as_array)
        .and_then(|items| items.first())
        .and_then(Value::as_object)
    {
        Some(map) if !map.is_empty() => map.clone(),
        _ => return Ok(()),
    };
    let object = root
        .as_object_mut()
        .ok_or_else(|| ScenarioError::Config("scenario root must be an object".into()))?;
    if !object.contains_key("spec") {
        object.insert("spec".into(), Value::Object(Map::new()));
    }
    let spec = object
        .get_mut("spec")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| ScenarioError::Config("scenario spec must be an object".into()))?;
    let parser = ArgStringParser {
        allow_overwrite: true,
        ..Default::default()
    };
    for (key, value) in first {
        parser
            .set(spec, &key, value)
            .map_err(|e| ScenarioError::Validation(e.to_string()))?;
    }
    Ok(())
}

/// Build a validated [`BenchmarkScenario`] from merged inputs and overrides.
///
/// With overrides, each entry gets its own clone of the merged root so one
/// strategy cannot mutate another. The resulting per-strategy specs are merged
/// by [`resolve_to_single_benchmark`], which concatenates their stream/rate and
/// constraint lists. The original override maps are preserved for re-export.
pub fn create_scenario(
    input: ScenarioInput,
    override_maps: Vec<Map<String, Value>>,
) -> Result<BenchmarkScenario, ScenarioError> {
    let root = merge_inputs(&input)?;

    if override_maps.is_empty() {
        let mut scenario: BenchmarkScenario =
            serde_json::from_value(root).map_err(|e| ScenarioError::Validation(e.to_string()))?;
        if scenario.benchmarks.is_empty() {
            scenario.benchmarks = default_benchmarks();
        }
        scenario
            .spec
            .validate()
            .map_err(ScenarioError::Validation)?;
        return Ok(scenario);
    }

    let mut benchmarks = Vec::new();
    for overrides in &override_maps {
        let mut copy = root.clone();
        let spec = copy
            .as_object_mut()
            .and_then(|object| object.get_mut("spec"))
            .and_then(Value::as_object_mut)
            .ok_or_else(|| ScenarioError::Config("scenario spec must be an object".into()))?;
        apply_override_map(spec, overrides).map_err(ScenarioError::Override)?;
        let scenario: BenchmarkScenario =
            serde_json::from_value(copy).map_err(|e| ScenarioError::Validation(e.to_string()))?;
        benchmarks.push(scenario.spec);
    }
    let spec = resolve_to_single_benchmark(benchmarks)?;
    spec.validate().map_err(ScenarioError::Validation)?;

    let metadata: BenchmarkMetadata = match root.get("metadata") {
        Some(metadata) => serde_json::from_value(metadata.clone())
            .map_err(|e| ScenarioError::Validation(e.to_string()))?,
        None => BenchmarkMetadata::default(),
    };
    let mut scenario = BenchmarkScenario {
        metadata,
        spec,
        benchmarks: default_benchmarks(),
    };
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

/// Build the raw scenario document for `guidellm config`, validating it but
/// keeping only explicitly-supplied keys (serde's `exclude_unset` analogue).
pub fn create_config_document(input: ScenarioInput) -> Result<Value, ScenarioError> {
    let root = merge_inputs(&input)?;
    let scenario: BenchmarkScenario = serde_json::from_value(root.clone())
        .map_err(|e| ScenarioError::Validation(e.to_string()))?;
    scenario
        .spec
        .validate()
        .map_err(ScenarioError::Validation)?;

    let mut document = root;
    normalize_keys(&mut document);
    mask_api_key(&mut document);
    Ok(document)
}

/// Mask a configured API key so `guidellm config` never writes the secret.
fn mask_api_key(root: &mut Value) {
    if let Some(api_key) = root.pointer_mut("/spec/backend/api_key") {
        if api_key.as_str().is_some_and(|value| !value.is_empty()) {
            *api_key = Value::String("**********".into());
        }
    }
}

/// Serialize a raw scenario document as YAML (used by `guidellm config`).
pub fn to_yaml_string(value: &Value) -> Result<String, ScenarioError> {
    serde_yaml::to_string(value).map_err(|e| ScenarioError::Validation(e.to_string()))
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
