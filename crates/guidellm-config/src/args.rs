//! Typed benchmark configuration (subset of Python BenchmarkArgs).

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BackendArgs {
    #[serde(rename = "openai_http")]
    OpenaiHttp(OpenaiHttpBackendArgs),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenaiHttpBackendArgs {
    pub target: String,
    #[serde(default)]
    pub model: String,
    #[serde(default = "default_chat_format")]
    pub request_format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<f64>,
    #[serde(default = "default_timeout_connect")]
    pub timeout_connect: Option<f64>,
    #[serde(default = "default_true")]
    pub http2: bool,
    #[serde(default = "default_true")]
    pub follow_redirects: bool,
    #[serde(default)]
    pub verify: bool,
    #[serde(default = "default_true")]
    pub validate_backend: bool,
    #[serde(default = "default_true")]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
}

fn default_chat_format() -> String {
    "/v1/chat/completions".into()
}
fn default_timeout_connect() -> Option<f64> {
    Some(10.0)
}
fn default_true() -> bool {
    true
}

impl Default for OpenaiHttpBackendArgs {
    fn default() -> Self {
        Self {
            target: "http://localhost:8000".into(),
            model: String::new(),
            request_format: default_chat_format(),
            api_key: None,
            timeout: None,
            timeout_connect: default_timeout_connect(),
            http2: true,
            follow_redirects: true,
            verify: false,
            validate_backend: true,
            stream: true,
            max_tokens: None,
        }
    }
}

impl BackendArgs {
    pub fn openai_http(args: OpenaiHttpBackendArgs) -> Self {
        Self::OpenaiHttp(args)
    }

    pub fn as_openai(&self) -> &OpenaiHttpBackendArgs {
        match self {
            Self::OpenaiHttp(a) => a,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TokenizerArgs {
    #[serde(alias = "hf_auto", rename = "huggingface_auto")]
    HuggingfaceAuto {
        #[serde(default)]
        model: String,
    },
}

impl Default for TokenizerArgs {
    fn default() -> Self {
        Self::HuggingfaceAuto {
            model: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProfileArgs {
    Synchronous {
        #[serde(default)]
        warmup: Option<f64>,
        #[serde(default)]
        cooldown: Option<f64>,
        #[serde(default)]
        rampup_duration: Option<f64>,
    },
    Concurrent {
        /// May be filled via `--override profile.streams ...`.
        #[serde(default, deserialize_with = "deserialize_streams")]
        streams: Vec<u64>,
        #[serde(default)]
        warmup: Option<f64>,
        #[serde(default)]
        cooldown: Option<f64>,
        #[serde(default)]
        rampup_duration: Option<f64>,
    },
}

fn deserialize_streams<'de, D>(deserializer: D) -> Result<Vec<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    coerce_streams_value(value).map_err(serde::de::Error::custom)
}

fn coerce_streams_value(value: Value) -> Result<Vec<u64>, String> {
    match value {
        Value::Null => Ok(Vec::new()),
        Value::Number(n) => n
            .as_u64()
            .map(|v| vec![v])
            .ok_or_else(|| "streams must be an integer".into()),
        Value::Array(arr) => arr
            .into_iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| "streams entries must be integers".into())
            })
            .collect(),
        Value::String(s) => {
            if let Ok(v) = serde_json::from_str::<Value>(&s) {
                coerce_streams_value(v)
            } else {
                s.parse()
                    .map(|v| vec![v])
                    .map_err(|_| "invalid streams".into())
            }
        }
        _ => Err("invalid streams value".into()),
    }
}

impl ProfileArgs {
    pub fn streams_list(&self) -> Vec<u64> {
        match self {
            Self::Synchronous { .. } => vec![1],
            Self::Concurrent { streams, .. } => streams.clone(),
        }
    }

    pub fn warmup(&self) -> Option<f64> {
        match self {
            Self::Synchronous { warmup, .. } | Self::Concurrent { warmup, .. } => *warmup,
        }
    }

    pub fn cooldown(&self) -> Option<f64> {
        match self {
            Self::Synchronous { cooldown, .. } | Self::Concurrent { cooldown, .. } => *cooldown,
        }
    }
}

/// Whether a triggered constraint stops only the current strategy or all remaining.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StoppingScope {
    #[default]
    Current,
    All,
}

/// Over-saturation constraint mode: stop on detection, or only observe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OverSaturationMode {
    #[default]
    Enforce,
    Monitor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConstraintArgs {
    MaxRequests {
        /// Omit when supplying via `--override constraints[N].count ...`.
        #[serde(default, alias = "value")]
        count: Option<ConstraintValue<u64>>,
        #[serde(default)]
        stopping_scope: StoppingScope,
    },
    MaxDuration {
        /// Omit when supplying via `--override constraints[N].seconds ...`.
        /// A value of `0` means no duration limit for that strategy.
        #[serde(default, alias = "value")]
        seconds: Option<ConstraintValue<f64>>,
        #[serde(default)]
        stopping_scope: StoppingScope,
    },
    MaxErrors {
        /// Omit when supplying via `--override constraints[N].count ...`.
        #[serde(default, alias = "value")]
        count: Option<ConstraintValue<u64>>,
        #[serde(default)]
        stopping_scope: StoppingScope,
    },
    MaxErrorRate {
        /// Omit when supplying via `--override constraints[N].rate ...`.
        #[serde(default)]
        rate: Option<ConstraintValue<f64>>,
        /// Sliding window size (request count). Matches Python default (30).
        #[serde(default = "default_error_window")]
        window: u64,
        #[serde(default)]
        stopping_scope: StoppingScope,
    },
    MaxGlobalErrorRate {
        /// Omit when supplying via `--override constraints[N].rate ...`.
        #[serde(default)]
        rate: Option<ConstraintValue<f64>>,
        /// Minimum processed requests before applying. Matches Python default (30).
        #[serde(default = "default_error_min_processed")]
        minimum: u64,
        #[serde(default)]
        stopping_scope: StoppingScope,
    },
    OverSaturation {
        #[serde(default)]
        mode: OverSaturationMode,
        #[serde(default = "default_osd_min_seconds")]
        min_seconds: f64,
        #[serde(default = "default_osd_max_window_seconds")]
        max_window_seconds: f64,
        #[serde(default = "default_osd_moe_threshold")]
        moe_threshold: f64,
        #[serde(default = "default_osd_minimum_ttft")]
        minimum_ttft: f64,
        #[serde(default = "default_osd_maximum_window_ratio")]
        maximum_window_ratio: f64,
        #[serde(default = "default_osd_minimum_window_size")]
        minimum_window_size: u64,
        #[serde(default = "default_osd_confidence")]
        confidence: f64,
        #[serde(default)]
        stopping_scope: StoppingScope,
    },
}

fn default_error_window() -> u64 {
    30
}
fn default_error_min_processed() -> u64 {
    30
}
fn default_osd_min_seconds() -> f64 {
    30.0
}
fn default_osd_max_window_seconds() -> f64 {
    120.0
}
fn default_osd_moe_threshold() -> f64 {
    2.0
}
fn default_osd_minimum_ttft() -> f64 {
    2.5
}
fn default_osd_maximum_window_ratio() -> f64 {
    0.75
}
fn default_osd_minimum_window_size() -> u64 {
    5
}
fn default_osd_confidence() -> f64 {
    0.95
}

impl ConstraintArgs {
    pub fn stopping_scope(&self) -> StoppingScope {
        match self {
            Self::MaxRequests { stopping_scope, .. }
            | Self::MaxDuration { stopping_scope, .. }
            | Self::MaxErrors { stopping_scope, .. }
            | Self::MaxErrorRate { stopping_scope, .. }
            | Self::MaxGlobalErrorRate { stopping_scope, .. }
            | Self::OverSaturation { stopping_scope, .. } => *stopping_scope,
        }
    }
}

/// Scalar or list (for per-strategy sweeps).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ConstraintValue<T> {
    Scalar(T),
    List(Vec<T>),
}

impl<T: Clone> ConstraintValue<T> {
    pub fn at(&self, index: usize) -> T {
        match self {
            Self::Scalar(v) => v.clone(),
            Self::List(list) => {
                if list.is_empty() {
                    panic!("empty constraint list");
                }
                list[index.min(list.len() - 1)].clone()
            }
        }
    }

    pub fn as_list(&self) -> Vec<T> {
        match self {
            Self::Scalar(v) => vec![v.clone()],
            Self::List(list) => list.clone(),
        }
    }

    pub fn extend_from(&mut self, other: &Self) {
        let mut list = self.as_list();
        list.extend(other.as_list());
        *self = Self::List(list);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchSpec {
    pub at_turn: usize,
    pub turns: usize,
    #[serde(default = "default_merge_after")]
    pub merge_after: usize,
    #[serde(default = "default_worker")]
    pub agent_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_prompt_tokens_stdev: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_prompt_tokens_min: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_prompt_tokens_max: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_tokens_stdev: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_tokens_min: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_tokens_max: Option<u64>,
}

fn default_merge_after() -> usize {
    1
}
fn default_worker() -> String {
    "worker".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DataArgs {
    SyntheticText(SyntheticTextDataArgs),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticTextDataArgs {
    pub prompt_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_stdev: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_min: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_max: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_stdev: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_min: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_max: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_prompt_tokens_stdev: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_prompt_tokens_min: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_prompt_tokens_max: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_tokens_stdev: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_tokens_min: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_tokens_max: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay_stdev: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay_min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay_max: Option<f64>,
    #[serde(default = "default_turns")]
    pub turns: usize,
    #[serde(default)]
    pub branches: Vec<BranchSpec>,
    /// Reserved for later tool-call DAG expansion (ignored in v1).
    #[serde(default, skip_serializing)]
    pub tool_call_turns: Vec<i64>,
    #[serde(default, skip_serializing)]
    pub server_tool_call_turns: Vec<i64>,
}

fn default_turns() -> usize {
    1
}

impl SyntheticTextDataArgs {
    pub fn validate(&self) -> Result<(), String> {
        for (i, branch) in self.branches.iter().enumerate() {
            let merge_turn = branch.at_turn + branch.merge_after;
            if merge_turn >= self.turns {
                return Err(format!(
                    "branches[{i}].at_turn={} + merge_after={} = {merge_turn} must be < turns={}",
                    branch.at_turn, branch.merge_after, self.turns
                ));
            }
            if branch.merge_after < 1 {
                return Err(format!("branches[{i}].merge_after must be >= 1"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OutputArgs {
    /// Print Python-comparable summary tables to stdout.
    Console,
    Json {
        #[serde(default = "default_json_path")]
        path: String,
    },
    Yaml {
        #[serde(default = "default_yaml_path")]
        path: String,
    },
}

fn default_json_path() -> String {
    "benchmarks.json".into()
}
fn default_yaml_path() -> String {
    "benchmarks.yaml".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerativeMetricsArgs {
    #[serde(default = "default_generative_kind")]
    pub kind: String,
    #[serde(default)]
    pub sample_size: Option<usize>,
    #[serde(default = "default_true")]
    pub prefer_response_metrics: bool,
}

fn default_generative_kind() -> String {
    "generative".into()
}

impl Default for GenerativeMetricsArgs {
    fn default() -> Self {
        Self {
            kind: default_generative_kind(),
            sample_size: None,
            prefer_response_metrics: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkArgs {
    pub backend: BackendArgs,
    pub profile: ProfileArgs,
    #[serde(default)]
    pub constraints: Vec<ConstraintArgs>,
    #[serde(default)]
    pub tokenizer: TokenizerArgs,
    pub data: Vec<DataArgs>,
    #[serde(default = "default_outputs")]
    pub outputs: Vec<OutputArgs>,
    #[serde(default)]
    pub metrics: GenerativeMetricsArgs,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_outputs() -> Vec<OutputArgs> {
    vec![
        OutputArgs::Console,
        OutputArgs::Json {
            path: default_json_path(),
        },
    ]
}
fn default_seed() -> u64 {
    42
}

impl BenchmarkArgs {
    pub fn validate(&self) -> Result<(), String> {
        if self.data.is_empty() {
            return Err("at least one --data source is required".into());
        }
        for d in &self.data {
            match d {
                DataArgs::SyntheticText(s) => s.validate()?,
            }
        }
        match &self.backend {
            BackendArgs::OpenaiHttp(b) => {
                if b.request_format != "/v1/chat/completions"
                    && b.request_format != "/v1/completions"
                {
                    return Err(format!(
                        "unsupported request_format '{}' (v1 supports chat/completions and completions only)",
                        b.request_format
                    ));
                }
            }
        }
        if let ProfileArgs::Concurrent { streams, .. } = &self.profile {
            if streams.is_empty() {
                return Err(
                    "concurrent profile requires streams (via profile or --override)".into(),
                );
            }
        }
        for (i, c) in self.constraints.iter().enumerate() {
            match c {
                ConstraintArgs::MaxDuration { seconds: None, .. } => {
                    return Err(format!(
                        "constraints[{i}]: max_duration.seconds is required \
                         (set on --constraint or via --override constraints[{i}].seconds)"
                    ));
                }
                ConstraintArgs::MaxRequests { count: None, .. } => {
                    return Err(format!(
                        "constraints[{i}]: max_requests.count is required \
                         (set on --constraint or via --override constraints[{i}].count)"
                    ));
                }
                ConstraintArgs::MaxErrors { count: None, .. } => {
                    return Err(format!(
                        "constraints[{i}]: max_errors.count is required \
                         (set on --constraint or via --override constraints[{i}].count)"
                    ));
                }
                ConstraintArgs::MaxErrorRate { rate: None, .. } => {
                    return Err(format!(
                        "constraints[{i}]: max_error_rate.rate is required \
                         (set on --constraint or via --override constraints[{i}].rate)"
                    ));
                }
                ConstraintArgs::MaxGlobalErrorRate { rate: None, .. } => {
                    return Err(format!(
                        "constraints[{i}]: max_global_error_rate.rate is required \
                         (set on --constraint or via --override constraints[{i}].rate)"
                    ));
                }
                ConstraintArgs::MaxErrorRate {
                    rate: Some(rate),
                    window,
                    ..
                } => {
                    if *window == 0 {
                        return Err(format!(
                            "constraints[{i}]: max_error_rate.window must be > 0"
                        ));
                    }
                    for (j, r) in rate.as_list().iter().enumerate() {
                        if !(0.0 < *r && *r < 1.0) {
                            return Err(format!(
                                "constraints[{i}]: rate[{j}]={r} must satisfy 0 < rate < 1"
                            ));
                        }
                    }
                }
                ConstraintArgs::MaxGlobalErrorRate {
                    rate: Some(rate),
                    minimum,
                    ..
                } => {
                    if *minimum == 0 {
                        return Err(format!(
                            "constraints[{i}]: max_global_error_rate.minimum must be > 0"
                        ));
                    }
                    for (j, r) in rate.as_list().iter().enumerate() {
                        if !(0.0 < *r && *r < 1.0) {
                            return Err(format!(
                                "constraints[{i}]: rate[{j}]={r} must satisfy 0 < rate < 1"
                            ));
                        }
                    }
                }
                ConstraintArgs::OverSaturation {
                    confidence,
                    maximum_window_ratio,
                    ..
                } => {
                    if !(0.0..=1.0).contains(confidence) {
                        return Err(format!(
                            "constraints[{i}]: over_saturation.confidence must be in [0, 1]"
                        ));
                    }
                    if !(0.0..=1.0).contains(maximum_window_ratio) {
                        return Err(format!(
                            "constraints[{i}]: over_saturation.maximum_window_ratio must be in [0, 1]"
                        ));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}
