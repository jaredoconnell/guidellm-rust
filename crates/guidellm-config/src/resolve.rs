//! CLI flag strings → [`BenchmarkScenario`], shared by the binary and tests.

use serde_json::{json, Map, Value};

use crate::overrides::parse_overrides;
use crate::scenario::{cli_field, cli_field_list, BenchmarkScenario, ScenarioError};

const BACKEND_KINDS: &[&str] = &["openai_http"];
const TOKENIZER_KINDS: &[&str] = &["huggingface_auto"];
const PROFILE_KINDS: &[&str] = &["synchronous", "concurrent"];
const CONSTRAINT_KINDS: &[&str] = &[
    "max_errors",
    "max_error_rate",
    "max_global_error_rate",
    "max_duration",
    "max_requests",
    "over_saturation",
];
const DATA_KINDS: &[&str] = &["synthetic_text"];
/// Serde names for [`crate::OutputArgs`].
pub const OUTPUT_KINDS: &[&str] = &["console", "json", "yaml"];

/// Require a registry config object with a known `kind`.
///
/// Message shape matches Python `_parse_and_check_kind_config`.
pub fn require_kind_config(flag: &str, value: &Value, kinds: &[&str]) -> Result<(), ScenarioError> {
    let usage = format!(
        "Expected format: kind=<type>,key=value,... or JSON/YAML object with a 'kind' field\n  Valid kinds: {}",
        kinds.join(", ")
    );
    let Some(obj) = value.as_object() else {
        return Err(ScenarioError::KindConfig(format!(
            "Invalid value for '{flag}': invalid config value (expected key=value pairs or JSON/YAML object).\n{usage}"
        )));
    };
    match obj.get("kind").and_then(Value::as_str) {
        Some(kind) if kinds.contains(&kind) => Ok(()),
        Some(kind) => Err(ScenarioError::KindConfig(format!(
            "Invalid value for '{flag}': invalid kind '{kind}'.\n{usage}"
        ))),
        None => Err(ScenarioError::KindConfig(format!(
            "Invalid value for '{flag}': missing required key 'kind'.\n{usage}"
        ))),
    }
}

fn insert_registry(
    fields: &mut Map<String, Value>,
    field: &str,
    flag: &str,
    raw: &str,
    kinds: &[&str],
) -> Result<(), ScenarioError> {
    let (k, v) = cli_field(field, raw)?;
    require_kind_config(flag, &v, kinds)?;
    fields.insert(k, v);
    Ok(())
}

fn insert_registry_list(
    fields: &mut Map<String, Value>,
    field: &str,
    flag: &str,
    raws: &[String],
    kinds: &[&str],
) -> Result<(), ScenarioError> {
    let (k, v) = cli_field_list(field, raws)?;
    if let Some(items) = v.as_array() {
        for item in items {
            require_kind_config(flag, item, kinds)?;
        }
    }
    fields.insert(k, v);
    Ok(())
}

/// Raw `guidellm run` options after clap parsing.
#[derive(Debug, Clone, Default)]
pub struct RunSpec {
    pub config: Option<BenchmarkScenario>,
    pub backend: Option<String>,
    pub tokenizer: Option<String>,
    pub profile: Option<String>,
    pub constraints: Vec<String>,
    pub data: Vec<String>,
    pub outputs: Vec<String>,
    /// `--override KEY VALUES` pairs.
    pub overrides: Vec<(String, String)>,
}

/// Resolve CLI fragments into one validated scenario.
pub fn build_run_scenario(spec: &RunSpec) -> Result<BenchmarkScenario, ScenarioError> {
    let mut fields = Map::new();
    if let Some(raw) = &spec.backend {
        insert_registry(&mut fields, "backend", "--backend", raw, BACKEND_KINDS)?;
    }
    if let Some(raw) = &spec.tokenizer {
        insert_registry(
            &mut fields,
            "tokenizer",
            "--tokenizer",
            raw,
            TOKENIZER_KINDS,
        )?;
    }
    if let Some(raw) = &spec.profile {
        let (k, mut v) = cli_field("profile", raw)?;
        require_kind_config("--profile", &v, PROFILE_KINDS)?;
        if let Some(obj) = v.as_object_mut() {
            if let Some(streams) = obj.get("streams").cloned() {
                if streams.is_number() {
                    obj.insert("streams".into(), Value::Array(vec![streams]));
                }
            }
        }
        fields.insert(k, v);
    }
    if !spec.constraints.is_empty() {
        insert_registry_list(
            &mut fields,
            "constraints",
            "--constraint",
            &spec.constraints,
            CONSTRAINT_KINDS,
        )?;
    }
    if !spec.data.is_empty() {
        insert_registry_list(&mut fields, "data", "--data", &spec.data, DATA_KINDS)?;
    }
    if !spec.outputs.is_empty() {
        insert_registry_list(
            &mut fields,
            "outputs",
            "--output",
            &spec.outputs,
            OUTPUT_KINDS,
        )?;
    } else if spec.config.is_none() {
        fields.insert(
            "outputs".into(),
            Value::Array(vec![json!({"kind": "console"}), json!({"kind": "json"})]),
        );
    }

    let override_maps = parse_overrides(&spec.overrides)?;

    if spec.config.is_none() {
        if !fields.contains_key("backend") {
            return Err(ScenarioError::Parse(
                "--backend is required (or provide --config)".into(),
            ));
        }
        if !fields.contains_key("data") {
            return Err(ScenarioError::Parse(
                "--data is required (or provide --config)".into(),
            ));
        }
        if !fields.contains_key("profile") {
            fields.insert("profile".into(), json!({"kind": "synchronous"}));
        }
        if !fields.contains_key("tokenizer") {
            fields.insert("tokenizer".into(), json!({"kind": "huggingface_auto"}));
        }
    }

    BenchmarkScenario::merge_cli(spec.config.clone(), fields, override_maps)
}
