//! CLI flag strings → [`BenchmarkScenario`], shared by the binary and tests.

use serde_json::{json, Map, Value};

use crate::overrides::parse_overrides;
use crate::scenario::{cli_field, cli_field_list, BenchmarkScenario, ScenarioError};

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
        let (k, v) = cli_field("backend", raw)?;
        fields.insert(k, v);
    }
    if let Some(raw) = &spec.tokenizer {
        let (k, v) = cli_field("tokenizer", raw)?;
        fields.insert(k, v);
    }
    if let Some(raw) = &spec.profile {
        let (k, mut v) = cli_field("profile", raw)?;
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
        let (k, v) = cli_field_list("constraints", &spec.constraints)?;
        fields.insert(k, v);
    }
    if !spec.data.is_empty() {
        let (k, v) = cli_field_list("data", &spec.data)?;
        fields.insert(k, v);
    }
    if !spec.outputs.is_empty() {
        let (k, v) = cli_field_list("outputs", &spec.outputs)?;
        fields.insert(k, v);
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
