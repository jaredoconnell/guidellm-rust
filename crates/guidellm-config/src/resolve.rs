//! CLI flag strings → [`BenchmarkScenario`], shared by the binary and tests.
//!
//! Accepted `kind` values are the serde enums in `args`. There is no parallel
//! allow-list: a fragment is accepted when that enum deserializes it, and the
//! "valid kinds" line is the variant list serde reports for an unknown tag.

use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};

use crate::args::{
    BackendArgs, ConstraintArgs, DataArgs, DataColumnMapperArgs, DataLoaderArgs, OutputArgs,
    ProfileArgs, TokenizerArgs,
};
use crate::overrides::parse_overrides;
use crate::scenario::{
    cli_field, cli_field_list, create_scenario, BenchmarkScenario, ScenarioError, ScenarioInput,
};

/// Require an output config whose `kind` is an [`OutputArgs`] variant.
pub fn require_output_kind(flag: &str, value: &Value) -> Result<(), ScenarioError> {
    accept_kind::<OutputArgs>(flag, value)
}

/// Accept `value` when `T` can deserialize it.
///
/// Error text matches Python `_parse_and_check_kind_config` for a missing or
/// unknown `kind`. Other serde failures (missing fields, bad types) pass
/// through so they are not misreported as an unknown kind.
fn accept_kind<T: DeserializeOwned>(flag: &str, value: &Value) -> Result<(), ScenarioError> {
    let usage = usage_line::<T>();
    let Some(obj) = value.as_object() else {
        return Err(ScenarioError::KindConfig(format!(
            "Invalid value for '{flag}': invalid config value (expected key=value pairs or JSON/YAML object).\n{usage}"
        )));
    };
    if obj.get("kind").is_none() {
        return Err(ScenarioError::KindConfig(format!(
            "Invalid value for '{flag}': missing required key 'kind'.\n{usage}"
        )));
    }
    match T::deserialize(value.clone()) {
        Ok(_) => Ok(()),
        Err(err) => {
            let msg = err.to_string();
            if let Some(kind) = obj.get("kind").and_then(Value::as_str) {
                // Only the tagged `kind` field. A nested unknown variant
                // (for example `request_format`) must keep the serde message.
                if msg.contains(&format!("unknown variant `{kind}`")) {
                    return Err(ScenarioError::KindConfig(format!(
                        "Invalid value for '{flag}': invalid kind '{kind}'.\n{usage}"
                    )));
                }
            }
            Err(ScenarioError::Validation(format!(
                "Invalid value for '{flag}': {msg}"
            )))
        }
    }
}

fn usage_line<T: DeserializeOwned>() -> String {
    format!(
        "Expected format: kind=<type>,key=value,... or JSON/YAML object with a 'kind' field\n  Valid kinds: {}",
        registered_kinds::<T>().join(", ")
    )
}

/// Variant names serde itself expects for `T`'s `kind` tag.
fn registered_kinds<T: DeserializeOwned>() -> Vec<String> {
    let probe = json!({"kind": "\u{0}not-a-kind"});
    let err = match T::deserialize(probe) {
        Ok(_) => return Vec::new(),
        Err(err) => err.to_string(),
    };
    expected_variants(&err).unwrap_or_default()
}

/// Parse ``expected `a` or `b` `` / ``expected one of `a`, `b` `` from a serde error.
fn expected_variants(message: &str) -> Option<Vec<String>> {
    let rest = message.split("expected ").nth(1)?;
    let rest = rest.split(" at line").next().unwrap_or(rest);
    let body = rest.trim().trim_start_matches("one of ");
    let kinds: Vec<String> = body
        .split('`')
        .enumerate()
        .filter(|(index, _)| index % 2 == 1)
        .map(|(_, kind)| kind.to_string())
        .filter(|kind| !kind.is_empty())
        .collect();
    if kinds.is_empty() {
        None
    } else {
        Some(kinds)
    }
}

fn insert_registry<T: DeserializeOwned>(
    fields: &mut Map<String, Value>,
    field: &str,
    flag: &str,
    raw: &str,
) -> Result<(), ScenarioError> {
    let (k, v) = cli_field(field, raw)?;
    accept_kind::<T>(flag, &v)?;
    fields.insert(k, v);
    Ok(())
}

fn insert_registry_list<T: DeserializeOwned>(
    fields: &mut Map<String, Value>,
    field: &str,
    flag: &str,
    raws: &[String],
) -> Result<(), ScenarioError> {
    let (k, v) = cli_field_list(field, raws)?;
    if let Some(items) = v.as_array() {
        for item in items {
            accept_kind::<T>(flag, item)?;
        }
    }
    fields.insert(k, v);
    Ok(())
}

/// Raw `guidellm run` options after clap parsing.
#[derive(Debug, Clone, Default)]
pub struct RunSpec {
    /// Merged `--config`/`--scenario` files, already unwrapped/normalized.
    pub config: Option<Value>,
    pub backend: Option<String>,
    pub tokenizer: Option<String>,
    pub profile: Option<String>,
    pub constraints: Vec<String>,
    pub data: Vec<String>,
    pub data_column_mapper: Option<String>,
    pub data_loader: Option<String>,
    pub data_preprocessors: Vec<String>,
    pub data_finalizer: Option<String>,
    pub metrics: Option<String>,
    pub seed: Option<String>,
    pub labels: Vec<String>,
    pub outputs: Vec<String>,
    /// `--override KEY VALUES` pairs.
    pub overrides: Vec<(String, String)>,
}

impl RunSpec {
    /// Parse explicitly-set CLI options into `BenchmarkArgs` fields.
    pub fn spec_fields(&self) -> Result<Map<String, Value>, ScenarioError> {
        let mut fields = Map::new();
        if let Some(raw) = &self.backend {
            insert_registry::<BackendArgs>(&mut fields, "backend", "--backend", raw)?;
        }
        if let Some(raw) = &self.tokenizer {
            insert_registry::<TokenizerArgs>(&mut fields, "tokenizer", "--tokenizer", raw)?;
        }
        if let Some(raw) = &self.profile {
            let (k, mut v) = cli_field("profile", raw)?;
            reject_removed_profile_fields(&v)?;
            accept_kind::<ProfileArgs>("--profile", &v)?;
            if let Some(obj) = v.as_object_mut() {
                if let Some(streams) = obj.get("streams").cloned() {
                    if streams.is_number() {
                        obj.insert("streams".into(), Value::Array(vec![streams]));
                    }
                }
            }
            fields.insert(k, v);
        }
        if !self.constraints.is_empty() {
            insert_registry_list::<ConstraintArgs>(
                &mut fields,
                "constraints",
                "--constraint",
                &self.constraints,
            )?;
        }
        if !self.data.is_empty() {
            insert_registry_list::<DataArgs>(&mut fields, "data", "--data", &self.data)?;
        }
        if let Some(raw) = &self.data_column_mapper {
            insert_registry::<DataColumnMapperArgs>(
                &mut fields,
                "data_column_mapper",
                "--data-column-mapper",
                raw,
            )?;
        }
        if let Some(raw) = &self.data_loader {
            insert_registry::<DataLoaderArgs>(&mut fields, "data_loader", "--data-loader", raw)?;
        }
        if !self.data_preprocessors.is_empty() {
            let (k, v) = cli_field_list("data_preprocessors", &self.data_preprocessors)?;
            fields.insert(k, v);
        }
        if let Some(raw) = &self.data_finalizer {
            let (k, v) = cli_field("data_finalizer", raw)?;
            fields.insert(k, v);
        }
        if let Some(raw) = &self.metrics {
            let (k, v) = cli_field("metrics", raw)?;
            fields.insert(k, v);
        }
        if let Some(raw) = &self.seed {
            let (k, v) = cli_field("seed", raw)?;
            fields.insert(k, v);
        }
        if !self.outputs.is_empty() {
            insert_registry_list::<OutputArgs>(&mut fields, "outputs", "--output", &self.outputs)?;
        }
        Ok(fields)
    }

    /// Parse `--label key=value` metadata.
    pub fn labels_map(&self) -> Result<Map<String, Value>, ScenarioError> {
        let mut labels = Map::new();
        for raw in &self.labels {
            let (key, value) = raw.split_once('=').ok_or_else(|| {
                ScenarioError::Validation(format!("--label expects key=value, got {raw}"))
            })?;
            labels.insert(key.to_string(), Value::String(value.to_string()));
        }
        Ok(labels)
    }

    /// Parse `--override KEY VALUES` occurrences into per-strategy documents.
    pub fn override_maps(&self) -> Result<Vec<Map<String, Value>>, ScenarioError> {
        Ok(parse_overrides(&self.overrides)?)
    }
}

/// Reject profile-level think-time keys removed when users moved to dataset
/// `requeue_delay`. Only the CLI path is checked; configs and saved reports
/// stay permissive so Python files still load.
fn reject_removed_profile_fields(value: &Value) -> Result<(), ScenarioError> {
    let Some(object) = value.as_object() else {
        return Ok(());
    };
    if object
        .keys()
        .any(|key| key == "think_time" || key.starts_with("think_time_"))
    {
        return Err(ScenarioError::Validation(
            "Invalid value for '--profile': think_time fields were removed; \
             think time comes from the dataset (synthetic_text delay* options)"
                .into(),
        ));
    }
    if object.contains_key("min_prefetch") {
        return Err(ScenarioError::Validation(
            "Invalid value for '--profile': min_prefetch was renamed to prefetch".into(),
        ));
    }
    Ok(())
}

/// Resolve CLI fragments and stacked config files into one validated scenario.
pub fn build_run_scenario(spec: &RunSpec) -> Result<BenchmarkScenario, ScenarioError> {
    let mut fields = spec.spec_fields()?;
    let has_config = spec.config.is_some();

    if !has_config {
        if !fields.contains_key("backend") {
            return Err(ScenarioError::Validation(
                "--backend is required (or provide --config)".into(),
            ));
        }
        if !fields.contains_key("data") {
            return Err(ScenarioError::Validation(
                "--data is required (or provide --config)".into(),
            ));
        }
        if !fields.contains_key("profile") {
            return Err(ScenarioError::Validation(
                "--profile is required (or provide --config)".into(),
            ));
        }
        if !fields.contains_key("tokenizer") {
            fields.insert("tokenizer".into(), json!({"kind": "huggingface_auto"}));
        }
        if spec.outputs.is_empty() {
            fields.insert(
                "outputs".into(),
                Value::Array(vec![
                    json!({"kind": "json", "path": "benchmarks.json"}),
                    json!({"kind": "csv", "path": "benchmarks.csv"}),
                ]),
            );
        }
    }

    let overrides = spec.override_maps()?;
    let benchmarks = if overrides.is_empty() {
        None
    } else {
        Some(overrides.iter().cloned().map(Value::Object).collect())
    };
    create_scenario(
        ScenarioInput {
            config: spec.config.clone(),
            cli_fields: fields,
            benchmarks,
            labels: spec.labels_map()?,
        },
        overrides,
    )
}

#[cfg(test)]
mod tests {
    use super::expected_variants;

    /// Serde's unknown-variant text is the kind registry.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn expected_variants_reads_serde_list() {
        let msg =
            "unknown variant `replay`, expected `synchronous` or `concurrent` at line 1 column 2";
        assert_eq!(
            expected_variants(msg).unwrap(),
            vec!["synchronous".to_string(), "concurrent".to_string()]
        );
        let many = "unknown variant `x`, expected one of `a`, `b`, `c`";
        assert_eq!(
            expected_variants(many).unwrap(),
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );
    }
}
