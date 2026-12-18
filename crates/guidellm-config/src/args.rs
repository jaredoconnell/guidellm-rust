//! Typed benchmark configuration (subset of Python BenchmarkArgs).

use std::collections::BTreeMap;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use guidellm_schemas::{
    default_warning_rules, AudioFormat, GenerationRequestArguments, GoodputSlo,
    SyntheticAudioContent, TransientPhaseConfig, WarningRuleArgs,
};

/// A registry value that stays typed when this port knows the `kind`, and keeps
/// the original JSON when it does not, so a Python report can still be re-exported.
#[derive(Debug, Clone)]
pub struct Lenient<T> {
    /// Typed value. Default when `raw` is `Some` (deserialization fell back).
    pub known: T,
    /// Original JSON when `T` could not deserialize it (unknown `kind`, etc.).
    pub raw: Option<Value>,
}

impl<T> Lenient<T> {
    /// Wrap an already-typed value with no raw fallback.
    pub fn known(value: T) -> Self {
        Self {
            known: value,
            raw: None,
        }
    }

    pub fn is_raw(&self) -> bool {
        self.raw.is_some()
    }
}

impl<T> std::ops::Deref for Lenient<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.known
    }
}

impl<T> std::ops::DerefMut for Lenient<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.known
    }
}

impl<T: Serialize> Serialize for Lenient<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if let Some(raw) = &self.raw {
            raw.serialize(serializer)
        } else {
            self.known.serialize(serializer)
        }
    }
}

impl<'de, T: DeserializeOwned + Default> Deserialize<'de> for Lenient<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        match serde_json::from_value::<T>(value.clone()) {
            Ok(known) => Ok(Self { known, raw: None }),
            Err(_) => Ok(Self {
                known: T::default(),
                raw: Some(value),
            }),
        }
    }
}

impl<T: Default> Default for Lenient<T> {
    fn default() -> Self {
        Self::known(T::default())
    }
}

/// List of registry values. `raw` is the original array when any element is an
/// unknown kind, so export writes the Python document back unchanged.
#[derive(Debug, Clone)]
pub struct LenientList<T> {
    /// Successfully-typed items (unknown-kind entries are simply omitted here).
    pub items: Vec<T>,
    /// Original array when any element failed to deserialize as `T`.
    pub raw: Option<Vec<Value>>,
}

impl<T> LenientList<T> {
    pub fn known(items: Vec<T>) -> Self {
        Self { items, raw: None }
    }

    pub fn is_raw(&self) -> bool {
        self.raw.is_some()
    }
}

impl<T> std::ops::Deref for LenientList<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.items
    }
}

impl<T> std::ops::DerefMut for LenientList<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.items
    }
}

impl<T: Serialize> Serialize for LenientList<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if let Some(raw) = &self.raw {
            raw.serialize(serializer)
        } else {
            self.items.serialize(serializer)
        }
    }
}

impl<'de, T: DeserializeOwned> Deserialize<'de> for LenientList<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let values = Vec::<Value>::deserialize(deserializer)?;
        let mut items = Vec::new();
        let mut unknown = false;
        for value in &values {
            match serde_json::from_value::<T>(value.clone()) {
                Ok(item) => items.push(item),
                Err(_) => unknown = true,
            }
        }
        Ok(Self {
            items,
            raw: if unknown { Some(values) } else { None },
        })
    }
}

impl<T> Default for LenientList<T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            raw: None,
        }
    }
}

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
    #[serde(default)]
    pub request_format: RequestFormat,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_api_key"
    )]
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
    /// Send `previous_response_id` instead of replaying history.
    /// Valid only with `request_format=/v1/responses`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub server_history: bool,
    #[serde(
        default,
        alias = "max_completion_tokens",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_tokens: Option<u64>,
    /// Route overrides keyed by default route (e.g. `/health`). Values are
    /// joined to `target` with exactly one leading `/` removed.
    #[serde(
        default = "default_api_routes",
        deserialize_with = "deserialize_api_routes",
        skip_serializing_if = "api_routes_is_default"
    )]
    pub api_routes: BTreeMap<String, String>,
    /// Extra arguments applied to generation, health validation, and models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extras: Option<GenerationRequestArguments>,
    /// What to do when a client tool-call turn returns no tool calls.
    /// `error_stop` (default), `ignore_continue`, or `ignore_stop`.
    #[serde(
        default = "default_tool_call_missing",
        skip_serializing_if = "is_default_tool_call_missing"
    )]
    pub tool_call_missing_behavior: String,
    /// Include prior reasoning text in multi-turn history. `false` disables,
    /// `true` wraps it in `<think>...</think>`, and a string is a template
    /// that must contain `{reasoning}`.
    #[serde(default, skip_serializing_if = "MultiturnReasoning::is_disabled")]
    pub multiturn_reasoning: MultiturnReasoning,
    /// Output sample rate for headerless PCM speech responses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_output_sample_rate: Option<u32>,
    /// Output channel count for headerless PCM speech responses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_output_channels: Option<u32>,
}

/// How reasoning text from a previous turn is formatted into history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MultiturnReasoning {
    Bool(bool),
    Template(String),
}

impl Default for MultiturnReasoning {
    fn default() -> Self {
        Self::Bool(false)
    }
}

impl MultiturnReasoning {
    pub fn is_disabled(&self) -> bool {
        matches!(self, Self::Bool(false))
    }

    /// Apply the configured format to prior reasoning text. Returns `None`
    /// when disabled or when there is no reasoning.
    pub fn wrap(&self, reasoning: Option<&str>) -> Option<String> {
        let text = reasoning.filter(|text| !text.is_empty())?;
        match self {
            Self::Bool(false) => None,
            Self::Bool(true) => Some(format!(" thinking{text}</think>")),
            Self::Template(template) => Some(template.replace("{reasoning}", text)),
        }
    }
}

/// OpenAI-compatible paths this port implements.
///
/// The serde name is the path string, so CLI `request_format=` and scenario
/// JSON stay the same shape. Adding a format is this enum plus the backend
/// body builder that matches it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RequestFormat {
    #[default]
    #[serde(rename = "/v1/chat/completions")]
    ChatCompletions,
    #[serde(rename = "/v1/completions")]
    Completions,
    #[serde(rename = "/v1/responses")]
    Responses,
    #[serde(rename = "/v1/embeddings")]
    Embeddings,
    #[serde(rename = "/pooling")]
    Pooling,
    #[serde(rename = "/v1/audio/transcriptions")]
    AudioTranscriptions,
    #[serde(rename = "/v1/audio/translations")]
    AudioTranslations,
    #[serde(rename = "/v1/audio/speech")]
    AudioSpeech,
}

impl RequestFormat {
    /// The wire path this format sends requests to, e.g. `/v1/chat/completions`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ChatCompletions => "/v1/chat/completions",
            Self::Completions => "/v1/completions",
            Self::Responses => "/v1/responses",
            Self::Embeddings => "/v1/embeddings",
            Self::Pooling => "/pooling",
            Self::AudioTranscriptions => "/v1/audio/transcriptions",
            Self::AudioTranslations => "/v1/audio/translations",
            Self::AudioSpeech => "/v1/audio/speech",
        }
    }
}

impl std::fmt::Display for RequestFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
fn default_timeout_connect() -> Option<f64> {
    // Python `OpenAIHTTPBackendArgs.timeout_connect` default.
    Some(5.0)
}
fn default_true() -> bool {
    true
}
fn default_tool_call_missing() -> String {
    "error_stop".into()
}
fn is_false(value: &bool) -> bool {
    !*value
}
fn is_true(value: &bool) -> bool {
    *value
}
fn is_default_tool_call_missing(value: &str) -> bool {
    value == "error_stop"
}

/// Default OpenAI-compatible routes, keyed by logical route.
pub const DEFAULT_API_PATHS: &[(&str, &str)] = &[
    ("/health", "health"),
    ("/v1/models", "v1/models"),
    ("/v1/completions", "v1/completions"),
    ("/v1/chat/completions", "v1/chat/completions"),
    ("/v1/embeddings", "v1/embeddings"),
    ("/v1/responses", "v1/responses"),
    ("/v1/audio/transcriptions", "v1/audio/transcriptions"),
    ("/v1/audio/translations", "v1/audio/translations"),
    ("/v1/audio/speech", "v1/audio/speech"),
    ("/pooling", "pooling"),
];

/// Complete default route map.
pub fn default_api_routes() -> BTreeMap<String, String> {
    DEFAULT_API_PATHS
        .iter()
        .map(|(route, path)| ((*route).to_string(), (*path).to_string()))
        .collect()
}

/// Merge user route overrides over the defaults, stripping exactly one leading
/// `/` from each user-provided path (upstream `merge_api_routes`).
fn deserialize_api_routes<'de, D>(deserializer: D) -> Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    let overrides = BTreeMap::<String, String>::deserialize(deserializer)?;
    let mut routes = default_api_routes();
    for (route, path) in overrides {
        routes.insert(route, path.strip_prefix('/').unwrap_or(&path).to_string());
    }
    Ok(routes)
}

fn api_routes_is_default(routes: &BTreeMap<String, String>) -> bool {
    *routes == default_api_routes()
}

/// Serialize the API key masked, matching upstream `SecretStr` dumps.
fn serialize_api_key<S: Serializer>(
    value: &Option<String>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value {
        Some(_) => serializer.serialize_str("**********"),
        None => serializer.serialize_none(),
    }
}

impl Default for OpenaiHttpBackendArgs {
    fn default() -> Self {
        Self {
            target: "http://localhost:8000".into(),
            model: String::new(),
            request_format: RequestFormat::default(),
            api_key: None,
            timeout: None,
            timeout_connect: default_timeout_connect(),
            http2: true,
            follow_redirects: true,
            verify: false,
            validate_backend: true,
            stream: true,
            server_history: false,
            max_tokens: None,
            api_routes: default_api_routes(),
            extras: None,
            tool_call_missing_behavior: default_tool_call_missing(),
            multiturn_reasoning: MultiturnReasoning::default(),
            audio_output_sample_rate: None,
            audio_output_channels: None,
        }
    }
}

impl Default for BackendArgs {
    fn default() -> Self {
        Self::OpenaiHttp(OpenaiHttpBackendArgs::default())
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

/// How many conversations to build before the benchmark clock starts.
///
/// `start` waits for trace conversations scheduled at time zero. On a dataset
/// that is not one trace, `start` waits for the worker count and the strategy
/// concurrency cap. A request-count constraint does not change `start`.
/// `scheduled` waits for the `max_requests` count when one is set, or the
/// `min_requests` count when that is the only request count. `max_requests`
/// wins when both are set. That count preloads a synthetic dataset to that
/// size. Without a request count it waits for every trace conversation due
/// inside `max_duration`. On a trace, `start` and a duration-window
/// `scheduled` also wait for the worker count and the strategy concurrency
/// cap when those are greater. `0` starts immediately. `-1` builds a finite
/// dataset first and raises when the source never ends. A positive count
/// waits for that many conversations, or until the dataset ends if it is
/// shorter, and replaces the automatic choice. Omitted uses `scheduled` when
/// the run has a `max_requests`, `min_requests`, or `max_duration` constraint.
/// A request count wins over `max_duration`. Otherwise omit means `start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MinPrefetch {
    #[default]
    Auto,
    Start,
    Scheduled,
    Count(i64),
}

fn deserialize_min_prefetch<'de, D>(deserializer: D) -> Result<MinPrefetch, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    match value {
        None | Some(Value::Null) => Ok(MinPrefetch::Auto),
        Some(Value::String(mode)) if mode == "start" => Ok(MinPrefetch::Start),
        Some(Value::String(mode)) if mode == "scheduled" => Ok(MinPrefetch::Scheduled),
        // Python's `prefetch="all"` loads every request from a finite dataset;
        // the port spells that as `-1`.
        Some(Value::String(mode)) if mode == "all" => Ok(MinPrefetch::Count(-1)),
        Some(Value::Number(number)) => {
            let Some(count) = number.as_i64() else {
                return Err(serde::de::Error::custom(
                    "prefetch must be 'start', 'scheduled', 'all', or an integer >= -1",
                ));
            };
            if count < -1 {
                return Err(serde::de::Error::custom(
                    "prefetch must be 'start', 'scheduled', 'all', or an integer >= -1",
                ));
            }
            Ok(MinPrefetch::Count(count))
        }
        _ => Err(serde::de::Error::custom(
            "prefetch must be 'start', 'scheduled', 'all', or an integer >= -1",
        )),
    }
}

fn is_auto_prefetch(value: &MinPrefetch) -> bool {
    matches!(value, MinPrefetch::Auto)
}

fn serialize_min_prefetch<S>(value: &MinPrefetch, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    match value {
        MinPrefetch::Auto => serializer.serialize_none(),
        MinPrefetch::Start => serializer.serialize_str("start"),
        MinPrefetch::Scheduled => serializer.serialize_str("scheduled"),
        MinPrefetch::Count(count) => serializer.serialize_i64(*count),
    }
}

fn reject_loader_min_prefetch<'de, D>(deserializer: D) -> Result<(), D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    if value.as_ref().is_some_and(|v| !v.is_null()) {
        return Err(serde::de::Error::custom(
            "prefetch belongs on --profile (for example kind=replay,prefetch=start). It is no longer a data-loader option",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProfileArgs {
    Synchronous {
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        warmup: TransientPhaseConfig,
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        cooldown: TransientPhaseConfig,
        #[serde(
            default,
            serialize_with = "serialize_rampup",
            deserialize_with = "deserialize_rampup"
        )]
        rampup_duration: Option<f64>,
        #[serde(
            default,
            rename = "prefetch",
            skip_serializing_if = "is_auto_prefetch",
            deserialize_with = "deserialize_min_prefetch",
            serialize_with = "serialize_min_prefetch"
        )]
        min_prefetch: MinPrefetch,
    },
    Concurrent {
        /// May be filled via `--override profile.streams ...`.
        #[serde(default, deserialize_with = "deserialize_streams")]
        streams: Vec<u64>,
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        warmup: TransientPhaseConfig,
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        cooldown: TransientPhaseConfig,
        #[serde(
            default,
            serialize_with = "serialize_rampup",
            deserialize_with = "deserialize_rampup"
        )]
        rampup_duration: Option<f64>,
        #[serde(
            default,
            rename = "prefetch",
            skip_serializing_if = "is_auto_prefetch",
            deserialize_with = "deserialize_min_prefetch",
            serialize_with = "serialize_min_prefetch"
        )]
        min_prefetch: MinPrefetch,
    },
    /// Trace replay. Arrival times come from the dataset, not a stream count.
    Replay {
        #[serde(default = "default_time_scale")]
        time_scale: f64,
        #[serde(default)]
        schedule_turn: ScheduleTurn,
        #[serde(
            default,
            rename = "prefetch",
            skip_serializing_if = "is_auto_prefetch",
            deserialize_with = "deserialize_min_prefetch",
            serialize_with = "serialize_min_prefetch"
        )]
        min_prefetch: MinPrefetch,
    },
    /// Send as fast as permits allow. `max_concurrency` null means uncapped.
    Throughput {
        #[serde(default)]
        max_concurrency: Option<u64>,
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        warmup: TransientPhaseConfig,
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        cooldown: TransientPhaseConfig,
        #[serde(
            default,
            serialize_with = "serialize_rampup",
            deserialize_with = "deserialize_rampup"
        )]
        rampup_duration: Option<f64>,
        #[serde(
            default,
            rename = "prefetch",
            skip_serializing_if = "is_auto_prefetch",
            deserialize_with = "deserialize_min_prefetch",
            serialize_with = "serialize_min_prefetch"
        )]
        min_prefetch: MinPrefetch,
    },
    /// Constant inter-arrival. `kind=async` is the same profile.
    #[serde(rename = "constant", alias = "async")]
    Constant(RateProfileArgs),
    Poisson(RateProfileArgs),
    Sweep {
        #[serde(default = "default_sweep_size")]
        sweep_size: u32,
        #[serde(default)]
        strategy_type: SweepStrategyType,
        #[serde(default = "default_sweep_concurrency")]
        max_concurrency: Option<u64>,
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        warmup: TransientPhaseConfig,
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        cooldown: TransientPhaseConfig,
        #[serde(
            default,
            serialize_with = "serialize_rampup",
            deserialize_with = "deserialize_rampup"
        )]
        rampup_duration: Option<f64>,
        #[serde(
            default,
            rename = "prefetch",
            skip_serializing_if = "is_auto_prefetch",
            deserialize_with = "deserialize_min_prefetch",
            serialize_with = "serialize_min_prefetch"
        )]
        min_prefetch: MinPrefetch,
    },
    Goodput {
        #[serde(default = "default_target_attainment")]
        target_attainment: f64,
        #[serde(default = "default_initial_streams")]
        initial_streams: u64,
        #[serde(default = "default_max_streams")]
        max_streams: u64,
        #[serde(default = "default_tolerance")]
        tolerance: f64,
        #[serde(default = "default_max_probes")]
        max_probes: u32,
        #[serde(default = "default_goodput_confidence")]
        confidence: f64,
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        warmup: TransientPhaseConfig,
        #[serde(
            default,
            deserialize_with = "deserialize_phase",
            serialize_with = "serialize_phase"
        )]
        cooldown: TransientPhaseConfig,
        #[serde(
            default,
            serialize_with = "serialize_rampup",
            deserialize_with = "deserialize_rampup"
        )]
        rampup_duration: Option<f64>,
        #[serde(
            default,
            rename = "prefetch",
            skip_serializing_if = "is_auto_prefetch",
            deserialize_with = "deserialize_min_prefetch",
            serialize_with = "serialize_min_prefetch"
        )]
        min_prefetch: MinPrefetch,
    },
    /// Throughput-knee search over explicit or generated concurrency points.
    Knee(KneeProfileArgs),
    /// N simulated users, each holding one conversation session at a time
    /// with a profile-defined think time between turns.
    Users(UsersProfileArgs),
}

/// Shared fields for constant and Poisson rate profiles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RateProfileArgs {
    #[serde(deserialize_with = "deserialize_rates")]
    pub rate: Vec<f64>,
    #[serde(default)]
    pub max_concurrency: Option<u64>,
    #[serde(
        default,
        deserialize_with = "deserialize_phase",
        serialize_with = "serialize_phase"
    )]
    pub warmup: TransientPhaseConfig,
    #[serde(
        default,
        deserialize_with = "deserialize_phase",
        serialize_with = "serialize_phase"
    )]
    pub cooldown: TransientPhaseConfig,
    #[serde(
        default,
        serialize_with = "serialize_rampup",
        deserialize_with = "deserialize_rampup"
    )]
    pub rampup_duration: Option<f64>,
    #[serde(
        default,
        rename = "prefetch",
        skip_serializing_if = "is_auto_prefetch",
        deserialize_with = "deserialize_min_prefetch",
        serialize_with = "serialize_min_prefetch"
    )]
    pub min_prefetch: MinPrefetch,
}

/// Fields of the `users` profile: one simulated user per entry, each running
/// one dataset conversation at a time. Think time between turns comes from the
/// dataset's `requeue_delay`; the profile only chooses how many sessions run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsersProfileArgs {
    /// May be filled via `--override profile.users ...`.
    #[serde(default, deserialize_with = "deserialize_users")]
    pub users: Vec<u64>,
    #[serde(
        default,
        deserialize_with = "deserialize_phase",
        serialize_with = "serialize_phase"
    )]
    pub warmup: TransientPhaseConfig,
    #[serde(
        default,
        deserialize_with = "deserialize_phase",
        serialize_with = "serialize_phase"
    )]
    pub cooldown: TransientPhaseConfig,
    #[serde(
        default,
        serialize_with = "serialize_rampup",
        deserialize_with = "deserialize_rampup"
    )]
    pub rampup_duration: Option<f64>,
    #[serde(
        default,
        rename = "prefetch",
        skip_serializing_if = "is_auto_prefetch",
        deserialize_with = "deserialize_min_prefetch",
        serialize_with = "serialize_min_prefetch"
    )]
    pub min_prefetch: MinPrefetch,
}

/// Fields of the `knee` profile: an initial concurrent sweep followed, when
/// `adaptive` is set, by one refinement pass around the detected knee.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KneeProfileArgs {
    /// Explicit initial concurrency points; at least five, strictly increasing.
    #[serde(default, deserialize_with = "deserialize_knee_initial_streams")]
    pub initial_streams: Option<Vec<u64>>,
    /// Lowest generated point when `initial_streams` is omitted.
    #[serde(default, deserialize_with = "deserialize_optional_lax_u64")]
    pub min_streams: Option<u64>,
    /// Highest generated point when `initial_streams` is omitted.
    #[serde(default, deserialize_with = "deserialize_optional_lax_u64")]
    pub max_streams: Option<u64>,
    /// Number of evenly spaced generated points when `initial_streams` is omitted.
    #[serde(default, deserialize_with = "deserialize_optional_lax_u64")]
    pub count: Option<u64>,
    /// Run one refinement grid around the detected knee.
    #[serde(default)]
    pub adaptive: bool,
    #[serde(
        default = "default_points_each_side",
        deserialize_with = "deserialize_lax_u32"
    )]
    pub points_each_side: u32,
    #[serde(default = "default_max_step", deserialize_with = "deserialize_lax_u32")]
    pub max_step: u32,
    #[serde(
        default,
        deserialize_with = "deserialize_phase",
        serialize_with = "serialize_phase"
    )]
    pub warmup: TransientPhaseConfig,
    #[serde(
        default,
        deserialize_with = "deserialize_phase",
        serialize_with = "serialize_phase"
    )]
    pub cooldown: TransientPhaseConfig,
    #[serde(
        default,
        serialize_with = "serialize_rampup",
        deserialize_with = "deserialize_rampup"
    )]
    pub rampup_duration: Option<f64>,
    #[serde(
        default,
        rename = "prefetch",
        skip_serializing_if = "is_auto_prefetch",
        deserialize_with = "deserialize_min_prefetch",
        serialize_with = "serialize_min_prefetch"
    )]
    pub min_prefetch: MinPrefetch,
}

impl KneeProfileArgs {
    /// Explicit initial points, or the evenly spaced points generated from
    /// `min_streams`/`max_streams`/`count` (Python's rounding formula). Empty
    /// when the configuration is incomplete; `ProfileArgs::validate` rejects
    /// that before a run starts.
    pub fn resolved_initial_streams(&self) -> Vec<u64> {
        if let Some(streams) = &self.initial_streams {
            return streams.clone();
        }
        let (Some(min), Some(max), Some(count)) = (self.min_streams, self.max_streams, self.count)
        else {
            return Vec::new();
        };
        let Some(steps) = count.checked_sub(1) else {
            return Vec::new();
        };
        if steps == 0 || min >= max {
            return Vec::new();
        }
        let span = max - min;
        (0..count)
            .map(|index| {
                let numerator = index as u128 * span as u128 + (steps as u128) / 2;
                min + (numerator / steps as u128) as u64
            })
            .collect()
    }

    /// Strategy rows: every initial point plus the largest refinement grid the
    /// adaptive pass could run.
    pub fn planned_strategy_count(&self) -> usize {
        let extra = if self.adaptive {
            2 * (self.points_each_side as usize) + 1
        } else {
            0
        };
        self.resolved_initial_streams().len() + extra
    }
}

/// Async leg of a sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SweepStrategyType {
    #[default]
    Constant,
    Poisson,
}

fn default_sweep_size() -> u32 {
    10
}
fn default_sweep_concurrency() -> Option<u64> {
    Some(512)
}
fn default_target_attainment() -> f64 {
    0.95
}
fn default_initial_streams() -> u64 {
    4
}
fn default_max_streams() -> u64 {
    1024
}
fn default_tolerance() -> f64 {
    0.1
}
fn default_max_probes() -> u32 {
    15
}
fn default_goodput_confidence() -> f64 {
    0.95
}
fn default_points_each_side() -> u32 {
    5
}
fn default_max_step() -> u32 {
    5
}

fn deserialize_rates<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    coerce_rates(value).map_err(serde::de::Error::custom)
}

fn coerce_rates(value: Value) -> Result<Vec<f64>, String> {
    match value {
        Value::Number(n) => n
            .as_f64()
            .map(|v| vec![v])
            .ok_or_else(|| "rate must be a number".into()),
        Value::Array(arr) => arr
            .into_iter()
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| "rate entries must be numbers".into())
            })
            .collect(),
        Value::String(s) => {
            if let Ok(v) = serde_json::from_str::<Value>(&s) {
                coerce_rates(v)
            } else {
                s.parse()
                    .map(|v| vec![v])
                    .map_err(|_| "invalid rate".into())
            }
        }
        _ => Err("rate requires at least one value".into()),
    }
}

/// How a replay profile turns trace timestamps into request targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleTurn {
    /// Keep the idle gap after each predecessor's recorded duration.
    #[default]
    IdleGap,
    /// Target `start + time_scale * relative_timestamp`.
    Timestamp,
}

fn default_time_scale() -> f64 {
    1.0
}

impl Default for ProfileArgs {
    fn default() -> Self {
        Self::Synchronous {
            warmup: TransientPhaseConfig::default(),
            cooldown: TransientPhaseConfig::default(),
            rampup_duration: None,
            min_prefetch: MinPrefetch::Auto,
        }
    }
}

fn deserialize_phase<'de, D>(deserializer: D) -> Result<TransientPhaseConfig, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    TransientPhaseConfig::from_json_value(&value).map_err(serde::de::Error::custom)
}

fn serialize_phase<S>(phase: &TransientPhaseConfig, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    // Inactive phases are the default object. JSON null fails Python's
    // `NonNegativeFloat` ramp and is only tolerated for warmup via a validator.
    phase.serialize(serializer)
}

fn serialize_rampup<S>(value: &Option<f64>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    // Internally `None` means inactive. Python's field is a float and rejects null.
    serializer.serialize_f64(value.unwrap_or(0.0))
}

fn deserialize_rampup<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<f64>::deserialize(deserializer)?;
    Ok(value.filter(|v| *v != 0.0))
}

fn deserialize_streams<'de, D>(deserializer: D) -> Result<Vec<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    coerce_count_list(value, "streams").map_err(serde::de::Error::custom)
}

fn deserialize_users<'de, D>(deserializer: D) -> Result<Vec<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    coerce_count_list(value, "users").map_err(serde::de::Error::custom)
}

/// Knee `initial_streams`: `null` or a list of positive integers. Pydantic
/// accepts integer-valued floats and numeric strings as elements but rejects
/// fractional floats, bare numbers, and JSON-encoded strings for the field
/// itself, so match that strictness instead of `coerce_count_list`.
fn deserialize_knee_initial_streams<'de, D>(deserializer: D) -> Result<Option<Vec<u64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    match value {
        Value::Null => Ok(None),
        Value::Array(items) => items
            .iter()
            .map(|item| match lax_u64(item) {
                Some(value) if value > 0 => Ok(value),
                _ => Err("initial_streams must contain only positive integers".to_string()),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
            .map_err(serde::de::Error::custom),
        _ => Err(serde::de::Error::custom(
            "initial_streams must be a list of positive integers",
        )),
    }
}

fn deserialize_optional_lax_u64<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    match value {
        Value::Null => Ok(None),
        other => lax_u64(&other)
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom("expected a non-negative integer")),
    }
}

fn deserialize_lax_u32<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    lax_u64(&value)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| serde::de::Error::custom("expected a non-negative integer"))
}

/// Pydantic-style lax integer: JSON integers, integral floats, and numeric
/// strings. Fractional floats are rejected rather than truncated.
fn lax_u64(value: &Value) -> Option<u64> {
    match value {
        Value::Number(number) => number.as_u64().or_else(|| integral_f64(number.as_f64())),
        Value::String(encoded) => {
            let encoded = encoded.trim();
            encoded
                .parse::<u64>()
                .ok()
                .or_else(|| integral_f64(encoded.parse::<f64>().ok()))
        }
        _ => None,
    }
}

fn integral_f64(value: Option<f64>) -> Option<u64> {
    value
        .filter(|value| value.is_finite() && *value >= 0.0 && value.fract() == 0.0)
        .filter(|value| *value <= u64::MAX as f64)
        .map(|value| value as u64)
}

/// Coerce a count-style profile field (`streams`, `users`) that arrives as a
/// number, list, or JSON-encoded string.
fn coerce_count_list(value: Value, field: &str) -> Result<Vec<u64>, String> {
    match value {
        Value::Null => Ok(Vec::new()),
        Value::Array(arr) => arr.into_iter().map(|v| coerce_count(v, field)).collect(),
        Value::String(encoded) => {
            match serde_json::from_str::<Value>(&encoded) {
                // A JSON array/number/string such as "[8,16]" or "8".
                Ok(Value::String(inner)) => parse_count(&inner, field).map(|v| vec![v]),
                Ok(parsed) => coerce_count_list(parsed, field),
                Err(_) => parse_count(&encoded, field).map(|v| vec![v]),
            }
        }
        other => coerce_count(other, field).map(|v| vec![v]),
    }
}

/// One count. Python truncates integer-valued floats (`8.0` → `8`), so match
/// that instead of requiring a JSON integer representation.
fn coerce_count(value: Value, field: &str) -> Result<u64, String> {
    match value {
        Value::Number(n) => {
            if let Some(value) = n.as_u64() {
                return Ok(value);
            }
            n.as_f64()
                .and_then(truncate_count)
                .ok_or_else(|| format!("{field} must be a non-negative integer"))
        }
        Value::String(s) => parse_count(&s, field),
        _ => Err(format!("{field} must be a non-negative integer")),
    }
}

fn parse_count(raw: &str, field: &str) -> Result<u64, String> {
    raw.parse::<f64>()
        .ok()
        .and_then(truncate_count)
        .ok_or_else(|| format!("invalid {field}"))
}

fn truncate_count(value: f64) -> Option<u64> {
    (value.is_finite() && value >= 0.0 && value <= u64::MAX as f64).then(|| value.trunc() as u64)
}

impl ProfileArgs {
    /// Strategy type name for each row the live view reserves up front.
    ///
    /// Adaptive profiles list every probe they might run. Rates and stream
    /// counts are filled in when that strategy actually starts.
    pub fn strategy_types(&self) -> Vec<String> {
        match self {
            Self::Synchronous { .. } => vec!["synchronous".into()],
            Self::Throughput { .. } => vec!["throughput".into()],
            Self::Concurrent { streams, .. } => {
                vec!["concurrent".into(); streams.len().max(1)]
            }
            Self::Constant(args) => vec!["constant".into(); args.rate.len().max(1)],
            Self::Poisson(args) => vec!["poisson".into(); args.rate.len().max(1)],
            Self::Sweep {
                sweep_size,
                strategy_type,
                ..
            } => {
                let n = (*sweep_size).max(2) as usize;
                let async_kind = match strategy_type {
                    SweepStrategyType::Constant => "constant",
                    SweepStrategyType::Poisson => "poisson",
                };
                let mut types = vec!["synchronous".into(), "throughput".into()];
                types.extend(std::iter::repeat_n(
                    async_kind.to_string(),
                    n.saturating_sub(2),
                ));
                types
            }
            Self::Goodput { max_probes, .. } => {
                vec!["concurrent".into(); (*max_probes).max(1) as usize]
            }
            Self::Knee(args) => vec!["concurrent".into(); args.planned_strategy_count()],
            Self::Replay { .. } => vec!["replay".into()],
            Self::Users(args) => vec!["users".into(); args.users.len().max(1)],
        }
    }

    /// How many strategy rows to reserve before adaptive profiles finish early.
    pub fn planned_strategy_count(&self) -> usize {
        match self {
            Self::Synchronous { .. } | Self::Replay { .. } | Self::Throughput { .. } => 1,
            Self::Concurrent { streams, .. } => streams.len().max(1),
            Self::Constant(args) | Self::Poisson(args) => args.rate.len().max(1),
            Self::Sweep { sweep_size, .. } => (*sweep_size).max(2) as usize,
            Self::Goodput { max_probes, .. } => (*max_probes).max(1) as usize,
            Self::Knee(args) => args.planned_strategy_count(),
            Self::Users(args) => args.users.len().max(1),
        }
    }

    pub fn streams_list(&self) -> Vec<u64> {
        match self {
            Self::Concurrent { streams, .. } => streams.clone(),
            Self::Knee(args) => args.resolved_initial_streams(),
            Self::Users(args) => args.users.clone(),
            _ => vec![1; self.planned_strategy_count()],
        }
    }

    pub fn warmup(&self) -> TransientPhaseConfig {
        match self {
            Self::Synchronous { warmup, .. }
            | Self::Concurrent { warmup, .. }
            | Self::Throughput { warmup, .. }
            | Self::Sweep { warmup, .. }
            | Self::Goodput { warmup, .. } => warmup.clone(),
            Self::Knee(args) => args.warmup.clone(),
            Self::Users(args) => args.warmup.clone(),
            Self::Constant(args) | Self::Poisson(args) => args.warmup.clone(),
            Self::Replay { .. } => TransientPhaseConfig::default(),
        }
    }

    pub fn cooldown(&self) -> TransientPhaseConfig {
        match self {
            Self::Synchronous { cooldown, .. }
            | Self::Concurrent { cooldown, .. }
            | Self::Throughput { cooldown, .. }
            | Self::Sweep { cooldown, .. }
            | Self::Goodput { cooldown, .. } => cooldown.clone(),
            Self::Knee(args) => args.cooldown.clone(),
            Self::Users(args) => args.cooldown.clone(),
            Self::Constant(args) | Self::Poisson(args) => args.cooldown.clone(),
            Self::Replay { .. } => TransientPhaseConfig::default(),
        }
    }

    pub fn rampup_duration(&self) -> f64 {
        match self {
            Self::Synchronous {
                rampup_duration, ..
            }
            | Self::Concurrent {
                rampup_duration, ..
            }
            | Self::Throughput {
                rampup_duration, ..
            }
            | Self::Sweep {
                rampup_duration, ..
            }
            | Self::Goodput {
                rampup_duration, ..
            } => rampup_duration.unwrap_or(0.0),
            Self::Knee(args) => args.rampup_duration.unwrap_or(0.0),
            Self::Users(args) => args.rampup_duration.unwrap_or(0.0),
            Self::Constant(args) | Self::Poisson(args) => args.rampup_duration.unwrap_or(0.0),
            Self::Replay { .. } => 0.0,
        }
    }

    /// Conversations to build before the clock starts. Omitted is [`MinPrefetch::Auto`].
    pub fn min_prefetch(&self) -> MinPrefetch {
        match self {
            Self::Synchronous { min_prefetch, .. }
            | Self::Concurrent { min_prefetch, .. }
            | Self::Replay { min_prefetch, .. }
            | Self::Throughput { min_prefetch, .. }
            | Self::Sweep { min_prefetch, .. }
            | Self::Goodput { min_prefetch, .. } => *min_prefetch,
            Self::Knee(args) => args.min_prefetch,
            Self::Users(args) => args.min_prefetch,
            Self::Constant(args) | Self::Poisson(args) => args.min_prefetch,
        }
    }

    pub fn defines_arrival_schedule(&self) -> bool {
        matches!(
            self,
            Self::Replay { .. } | Self::Constant(_) | Self::Poisson(_)
        )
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
    /// Stop once this many requests have finished. Queuing continues until then
    /// so the pipeline stays full, unlike `max_requests`.
    MinRequests {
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
            | Self::MinRequests { stopping_scope, .. }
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
    /// Resolve `index`, clamping past the end to the last list element.
    ///
    /// Returns `None` only for an empty list. `BenchmarkArgs::validate` rejects
    /// empty lists before this is reached in normal runs, but this stays
    /// non-panicking for callers that construct values programmatically.
    pub fn at(&self, index: usize) -> Option<T> {
        match self {
            Self::Scalar(v) => Some(v.clone()),
            Self::List(list) => list.get(index.min(list.len().saturating_sub(1))).cloned(),
        }
    }

    pub fn as_list(&self) -> Vec<T> {
        match self {
            Self::Scalar(v) => vec![v.clone()],
            Self::List(list) => list.clone(),
        }
    }

    /// `true` when this is a `List` with zero elements. [`Self::at`] returns
    /// `None` for such lists; scalars are never empty.
    pub fn is_empty_list(&self) -> bool {
        matches!(self, Self::List(list) if list.is_empty())
    }

    pub fn extend_from(&mut self, other: &Self) {
        match self {
            // Already a list: extend in place instead of cloning self's list too.
            Self::List(list) => list.extend(other.as_list()),
            Self::Scalar(v) => {
                let mut list = vec![v.clone()];
                list.extend(other.as_list());
                *self = Self::List(list);
            }
        }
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

/// Local file shared by columnar loaders and trace sources.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileDataArgs {
    pub path: String,
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub load_kwargs: serde_json::Map<String, Value>,
}

/// SQL dataset. The URI scheme selects the driver; only `sqlite` is implemented.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbFileDataArgs {
    pub uri: String,
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub load_kwargs: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DataArgs {
    SyntheticText(SyntheticTextDataArgs),
    SyntheticAudio(SyntheticAudioDataArgs),
    /// Local JSON array or JSONL file. Nested `source` for traces.
    #[serde(rename = "json_file")]
    JsonFile(FileDataArgs),
    /// Local Parquet file. Rows become the same JSON objects as JSONL.
    #[serde(rename = "parquet_file")]
    ParquetFile(FileDataArgs),
    /// One row per line of a `.txt` or `.text` file, column `text`.
    #[serde(rename = "text_file")]
    TextFile(FileDataArgs),
    /// Headered CSV table.
    #[serde(rename = "csv_file")]
    CsvFile(FileDataArgs),
    /// Arrow IPC file.
    #[serde(rename = "arrow_file")]
    ArrowFile(FileDataArgs),
    /// WebDataset-style tar of text samples. Not a columnar table.
    #[serde(rename = "tar_file")]
    TarFile(FileDataArgs),
    /// SQL query against a database URI. Runtime supports `sqlite` only.
    #[serde(rename = "db_file")]
    DbFile(DbFileDataArgs),
    /// Hugging Face dataset repo. JSON, JSONL, or Parquet snapshots.
    #[serde(rename = "huggingface", alias = "hf")]
    HuggingFace {
        #[serde(alias = "src", alias = "from", alias = "path", alias = "name")]
        source: String,
        #[serde(default)]
        load_kwargs: serde_json::Map<String, Value>,
    },
    #[serde(rename = "trace_synthetic")]
    TraceSynthetic(TraceDataArgs),
    Mooncake(MooncakeTraceArgs),
    Weka(WekaTraceArgs),
    #[serde(alias = "opentelemetry")]
    Otel(OtelTraceArgs),
}

impl DataArgs {
    /// Named-field table. Field binding applies only to these kinds.
    pub fn is_columnar(&self) -> bool {
        matches!(
            self,
            Self::JsonFile(_)
                | Self::ParquetFile(_)
                | Self::TextFile(_)
                | Self::CsvFile(_)
                | Self::ArrowFile(_)
                | Self::DbFile(_)
                | Self::HuggingFace { .. }
        )
    }

    pub fn is_trace(&self) -> bool {
        matches!(
            self,
            Self::TraceSynthetic(_) | Self::Mooncake(_) | Self::Weka(_) | Self::Otel(_)
        )
    }

    pub fn is_tar(&self) -> bool {
        matches!(self, Self::TarFile(_))
    }

    pub fn is_synthetic(&self) -> bool {
        matches!(self, Self::SyntheticText(_) | Self::SyntheticAudio(_))
    }
}

/// Shared trace timing and column options. Format-specific defaults are applied
/// by the loader when a column name is omitted.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceDataArgs {
    pub source: Box<DataArgs>,
    #[serde(default)]
    pub timestamp_column: Option<String>,
    #[serde(default)]
    pub prompt_tokens_column: Option<String>,
    #[serde(default)]
    pub output_tokens_column: Option<String>,
    #[serde(default)]
    pub duration_column: Option<String>,
    #[serde(default)]
    pub conversation_id_column: Option<String>,
    #[serde(default)]
    pub max_wait: Option<f64>,
    #[serde(default)]
    pub max_session_wait: Option<f64>,
    #[serde(default)]
    pub min_concurrent_sessions: Option<u64>,
    /// Delay sessions so at most this many overlap in steady state. Each
    /// session after the first N starts when session i-N finishes on the
    /// idle-gap critical path (recorded request durations), but never earlier
    /// than its original start. Requires recorded durations; single-request
    /// sessions without a duration are left in place.
    #[serde(default)]
    pub max_concurrent_sessions: Option<u64>,
    #[serde(default = "default_time_scale")]
    pub time_scale: f64,
    /// Calculate each parent turn's `requeue_delay` from recorded trace gaps.
    /// Think-time profiles use it; the replay profile ignores it.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub calculate_requeue_delay: bool,
    #[serde(default = "default_copies")]
    pub copies: u32,
    #[serde(default = "default_copy_offset")]
    pub copy_offset: f64,
    /// How synthetic prompt text is produced. Omitted means `zipf`.
    #[serde(default, skip_serializing_if = "is_zipf_filler")]
    pub filler: FillerKind,
    /// Text file for `filler=corpus`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filler_path: Option<String>,
    #[serde(default)]
    pub load_kwargs: serde_json::Map<String, Value>,
}

fn default_copies() -> u32 {
    1
}
fn default_copy_offset() -> f64 {
    1.0
}

impl TraceDataArgs {
    pub fn timestamp_column(&self, default: &str) -> String {
        self.timestamp_column.as_deref().unwrap_or(default).into()
    }
    pub fn prompt_tokens_column(&self, default: &str) -> String {
        self.prompt_tokens_column
            .as_deref()
            .unwrap_or(default)
            .into()
    }
    pub fn output_tokens_column(&self, default: &str) -> String {
        self.output_tokens_column
            .as_deref()
            .unwrap_or(default)
            .into()
    }
    pub fn duration_column(&self) -> String {
        self.duration_column.as_deref().unwrap_or("duration").into()
    }

    pub fn validate_filler(&self) -> Result<(), String> {
        validate_filler(self.filler, self.filler_path.as_deref())
    }

    /// Reject concurrent-session bounds outside their allowed range. Field
    /// bounds (`>= 1`) are checked before the cross-field bound, matching
    /// upstream Pydantic's `ge=1` then `model_validator` order.
    pub fn validate_concurrent_sessions(&self) -> Result<(), String> {
        if self.min_concurrent_sessions.is_some_and(|value| value < 1) {
            return Err("min_concurrent_sessions must be >= 1".into());
        }
        if self.max_concurrent_sessions.is_some_and(|value| value < 1) {
            return Err("max_concurrent_sessions must be >= 1".into());
        }
        if let (Some(min), Some(max)) = (self.min_concurrent_sessions, self.max_concurrent_sessions)
        {
            if min > max {
                return Err(
                    "min_concurrent_sessions cannot be greater than max_concurrent_sessions".into(),
                );
            }
        }
        Ok(())
    }

    /// Merge trace-level `load_kwargs` into the nested `source`, matching Python
    /// `TraceDataArgs.merge_kwargs` (`deep_update(source.load_kwargs, self.load_kwargs)`).
    pub fn merge_load_kwargs_into_source(&mut self) {
        if self.load_kwargs.is_empty() {
            return;
        }
        if let Some(target) = data_args_load_kwargs_mut(&mut self.source) {
            deep_merge_json_maps(target, &self.load_kwargs);
        }
    }

    /// Clone `source` with trace `load_kwargs` merged in (for loaders that must not mutate config).
    pub fn load_source_args(&self) -> DataArgs {
        let mut source = (*self.source).clone();
        if self.load_kwargs.is_empty() {
            return source;
        }
        if let Some(target) = data_args_load_kwargs_mut(&mut source) {
            deep_merge_json_maps(target, &self.load_kwargs);
        }
        source
    }
}

fn data_args_load_kwargs_mut(data: &mut DataArgs) -> Option<&mut Map<String, Value>> {
    match data {
        DataArgs::JsonFile(file)
        | DataArgs::ParquetFile(file)
        | DataArgs::TextFile(file)
        | DataArgs::CsvFile(file)
        | DataArgs::ArrowFile(file)
        | DataArgs::TarFile(file) => Some(&mut file.load_kwargs),
        DataArgs::DbFile(file) => Some(&mut file.load_kwargs),
        DataArgs::HuggingFace { load_kwargs, .. } => Some(load_kwargs),
        _ => None,
    }
}

/// Overlay wins on conflicts; nested objects are merged recursively.
fn deep_merge_json_maps(base: &mut Map<String, Value>, overlay: &Map<String, Value>) {
    for (key, val) in overlay {
        if let Value::Object(overlay_map) = val {
            if let Some(Value::Object(base_map)) = base.get_mut(key) {
                deep_merge_json_maps(base_map, overlay_map);
                continue;
            }
        }
        base.insert(key.clone(), val.clone());
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MooncakeTraceArgs {
    #[serde(flatten)]
    pub trace: TraceDataArgs,
    #[serde(default = "default_hash_ids_column")]
    pub hash_ids_column: String,
    #[serde(default = "default_mooncake_block")]
    pub hash_id_block_size: u64,
}

fn default_hash_ids_column() -> String {
    "hash_ids".into()
}
fn default_mooncake_block() -> u64 {
    512
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HashIdScope {
    #[default]
    Global,
    Local,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WekaTraceArgs {
    #[serde(flatten)]
    pub trace: TraceDataArgs,
    #[serde(default = "default_hash_ids_column")]
    pub hash_ids_column: String,
    #[serde(default = "default_weka_block")]
    pub hash_id_block_size: u64,
    #[serde(default)]
    pub hash_id_scope: HashIdScope,
    #[serde(default)]
    pub max_context_len: Option<u64>,
    #[serde(default)]
    pub tools: Option<Value>,
    #[serde(default)]
    pub tool_response_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_response_tokens_stdev: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_response_tokens_min: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_response_tokens_max: Option<u64>,
}

fn default_weka_block() -> u64 {
    64
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OtelHistory {
    #[default]
    Trace,
    Runtime,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OtelTraceArgs {
    #[serde(flatten)]
    pub trace: TraceDataArgs,
    #[serde(default = "default_spans_column")]
    pub spans_column: String,
    #[serde(default = "default_trace_id_column")]
    pub trace_id_column: String,
    #[serde(default = "default_span_timestamp")]
    pub span_timestamp_field: String,
    #[serde(default = "default_input_token_attrs")]
    pub input_tokens_attributes: Vec<String>,
    #[serde(default = "default_output_token_attrs")]
    pub output_tokens_attributes: Vec<String>,
    #[serde(default)]
    pub history: OtelHistory,
    #[serde(default = "default_tool_choice")]
    pub tool_choice: String,
}

fn default_spans_column() -> String {
    "spans".into()
}
fn default_trace_id_column() -> String {
    "trace_id".into()
}
fn default_span_timestamp() -> String {
    "start_time".into()
}
fn default_tool_choice() -> String {
    "required".into()
}
fn default_input_token_attrs() -> Vec<String> {
    vec![
        "gen_ai.usage.input_tokens".into(),
        "gen_ai.usage.prompt_tokens".into(),
    ]
}
fn default_output_token_attrs() -> Vec<String> {
    vec![
        "gen_ai.usage.output_tokens".into(),
        "gen_ai.usage.completion_tokens".into(),
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticAudioDataArgs {
    /// Duration of each generated clip in seconds.
    #[serde(default = "default_audio_duration_seconds")]
    pub duration_seconds: f64,
    /// Sample rate of generated audio in hertz.
    #[serde(default = "default_audio_sample_rate")]
    pub sample_rate: u32,
    /// Waveform content to generate.
    #[serde(default)]
    pub content: SyntheticAudioContent,
    /// Encoded output format. `ogg`/`aac` parse for parity but are rejected by
    /// this port at data-source construction.
    #[serde(default)]
    pub format: AudioFormat,
}

impl SyntheticAudioDataArgs {
    pub fn validate(&self) -> Result<(), String> {
        if self.duration_seconds <= 0.0 {
            return Err("synthetic_audio duration_seconds must be > 0".into());
        }
        if self.sample_rate == 0 {
            return Err("synthetic_audio sample_rate must be > 0".into());
        }
        Ok(())
    }
}

fn default_audio_duration_seconds() -> f64 {
    1.0
}

fn default_audio_sample_rate() -> u32 {
    16_000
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
    /// Main-chain turns that request a client tool call. An int `N` is the
    /// first `N` turns, `-1` is every turn, and a list is explicit indices.
    #[serde(
        default,
        deserialize_with = "deserialize_tool_turns",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tool_call_turns: Vec<i64>,
    #[serde(
        default,
        deserialize_with = "deserialize_tool_turns",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub server_tool_call_turns: Vec<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_response_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_response_tokens_stdev: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_response_tokens_min: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_response_tokens_max: Option<u64>,
    /// How prompt text is produced. Omitted means `zipf`.
    #[serde(default, skip_serializing_if = "is_zipf_filler")]
    pub filler: FillerKind,
    /// Text file for `filler=corpus`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filler_path: Option<String>,
}

/// Prompt text generator selected on `--data`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FillerKind {
    /// Zipf sample of common English words, encoded in chunks.
    #[default]
    Zipf,
    /// Python `Faker.text()` lorem, including its character budgets.
    Faker,
    /// Repeated pad token for debugging token counts.
    Debug,
    /// Words in order from `filler_path`.
    Corpus,
}

fn is_zipf_filler(kind: &FillerKind) -> bool {
    *kind == FillerKind::Zipf
}

pub fn validate_filler(kind: FillerKind, path: Option<&str>) -> Result<(), String> {
    match kind {
        FillerKind::Corpus => {
            if path.map(str::is_empty).unwrap_or(true) {
                return Err("filler=corpus requires filler_path".into());
            }
        }
        FillerKind::Zipf | FillerKind::Faker | FillerKind::Debug => {
            if path.is_some() {
                return Err("filler_path is only valid with filler=corpus".into());
            }
        }
    }
    Ok(())
}

fn deserialize_tool_turns<'de, D>(deserializer: D) -> Result<Vec<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    coerce_tool_turns(value).map_err(serde::de::Error::custom)
}

/// Expand `tool_call_turns` the way Python does: a positive int is a prefix
/// length, `-1` is stored until `turns` is known, and a list is indices.
pub fn coerce_tool_turns(value: Value) -> Result<Vec<i64>, String> {
    match value {
        Value::Null => Ok(Vec::new()),
        Value::Number(n) => {
            let n = n
                .as_i64()
                .ok_or_else(|| "tool turns must be integers".to_string())?;
            if n == -1 {
                Ok(vec![-1])
            } else if n < 0 {
                Err(format!("tool turn count must be >= -1, got {n}"))
            } else {
                Ok((0..n).collect())
            }
        }
        Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                let n = item
                    .as_i64()
                    .ok_or_else(|| "tool turn indices must be integers".to_string())?;
                out.push(n);
            }
            Ok(out)
        }
        Value::String(text) => {
            if let Ok(parsed) = serde_json::from_str::<Value>(&text) {
                coerce_tool_turns(parsed)
            } else {
                let n: i64 = text
                    .parse()
                    .map_err(|_| format!("invalid tool turns value {text}"))?;
                coerce_tool_turns(Value::Number(n.into()))
            }
        }
        _ => Err("tool turns must be an int, -1, or a list of indices".into()),
    }
}

fn default_turns() -> usize {
    1
}

fn expand_tool_indices(raw: &[i64], turns: usize, name: &str) -> Result<Vec<usize>, String> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    if raw.contains(&-1) {
        if raw.len() != 1 {
            return Err(format!("{name}=-1 cannot be combined with other indices"));
        }
        return Ok((0..turns).collect());
    }
    let mut indices = Vec::new();
    for value in raw {
        if *value < 0 {
            return Err(format!("{name} index {value} is out of range"));
        }
        let index = *value as usize;
        if index >= turns {
            return Err(format!(
                "{name} index {index} is out of range for turns={turns}"
            ));
        }
        if !indices.contains(&index) {
            indices.push(index);
        }
    }
    indices.sort_unstable();
    Ok(indices)
}

impl SyntheticTextDataArgs {
    /// Resolve client and server tool-turn indices against `turns`.
    pub fn resolved_tool_turns(&self) -> Result<(Vec<usize>, Vec<usize>), String> {
        let client = expand_tool_indices(&self.tool_call_turns, self.turns, "tool_call_turns")?;
        let server = expand_tool_indices(
            &self.server_tool_call_turns,
            self.turns,
            "server_tool_call_turns",
        )?;
        for index in &client {
            if server.contains(index) {
                return Err(format!(
                    "turn {index} is in both tool_call_turns and server_tool_call_turns"
                ));
            }
        }
        Ok((client, server))
    }

    pub fn validate(&self) -> Result<(), String> {
        validate_filler(self.filler, self.filler_path.as_deref())?;
        self.resolved_tool_turns()?;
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
    /// Self-contained HTML report. Template, CSS, and JS match the Python package.
    Html {
        #[serde(default = "default_html_path")]
        path: String,
    },
    /// Tabular extract. Column groups follow Python `GenerativeBenchmarkerCSV`.
    Csv {
        #[serde(default = "default_csv_path")]
        path: String,
    },
    /// Accepted so Python reports load. Selecting it as an output is an error.
    Plot {
        #[serde(default = "default_plot_path")]
        path: String,
    },
}

fn default_json_path() -> String {
    "benchmarks.json".into()
}
fn default_yaml_path() -> String {
    "benchmarks.yaml".into()
}
fn default_html_path() -> String {
    "benchmarks.html".into()
}
fn default_csv_path() -> String {
    "benchmarks.csv".into()
}
fn default_plot_path() -> String {
    "benchmarks.png".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerativeMetricsArgs {
    #[serde(default = "default_generative_kind")]
    pub kind: String,
    #[serde(default)]
    pub sample_size: Option<usize>,
    #[serde(default = "default_true")]
    pub prefer_response_metrics: bool,
    /// Latency objectives. None skips goodput fields on the report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slo: Option<GoodputSlo>,
    /// Two-sided confidence for schedule-metric intervals. `null` disables them.
    #[serde(
        default = "default_confidence",
        skip_serializing_if = "is_default_confidence"
    )]
    pub confidence: Option<f64>,
    /// Post-benchmark warning rules. Omit to use the built-in rules.
    #[serde(default = "default_warning_rules")]
    pub warnings: Vec<WarningRuleArgs>,
}

fn is_default_confidence(value: &Option<f64>) -> bool {
    matches!(value, Some(level) if (*level - 0.95).abs() < 1e-12)
}

fn default_confidence() -> Option<f64> {
    Some(0.95)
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
            slo: None,
            confidence: Some(0.95),
            warnings: default_warning_rules(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkArgs {
    pub backend: Lenient<BackendArgs>,
    pub profile: Lenient<ProfileArgs>,
    #[serde(default)]
    pub constraints: LenientList<ConstraintArgs>,
    #[serde(default)]
    pub tokenizer: Lenient<TokenizerArgs>,
    pub data: LenientList<DataArgs>,
    #[serde(default = "default_outputs")]
    pub outputs: LenientList<OutputArgs>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_column_mapper: Option<Lenient<DataColumnMapperArgs>>,
    /// Iteration options. Absent means one pass over a finite dataset (`samples=-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_loader: Option<Lenient<DataLoaderArgs>>,
    /// Stored for Python round-trip. This port does not run them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data_preprocessors: Vec<Value>,
    /// Stored for Python round-trip. This port does not run it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_finalizer: Option<Value>,
    #[serde(default)]
    pub metrics: GenerativeMetricsArgs,
    #[serde(
        default = "default_seed",
        serialize_with = "serialize_seed",
        deserialize_with = "deserialize_seed"
    )]
    pub seed: u64,
}

fn default_outputs() -> LenientList<OutputArgs> {
    // Python `BenchmarkArgs.outputs` default is json + csv. Console tables are
    // printed separately and are not part of that default list.
    LenientList::known(vec![
        OutputArgs::Json {
            path: default_json_path(),
        },
        OutputArgs::Csv {
            path: default_csv_path(),
        },
    ])
}
fn default_seed() -> u64 {
    42
}

/// Wire form is `{kind, value}`. The in-memory value stays a bare integer.
fn serialize_seed<S>(seed: &u64, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    use serde::ser::SerializeMap;
    let mut map = serializer.serialize_map(Some(2))?;
    map.serialize_entry("kind", "static")?;
    map.serialize_entry("value", seed)?;
    map.end()
}

/// Accept a bare non-negative integer or `{kind: static, value: N}`.
///
/// Negative seeds are rejected instead of wrapping to a huge `u64`.
fn seed_from_value(value: &Value) -> Option<u64> {
    match value {
        Value::Number(n) => n
            .as_u64()
            .or_else(|| n.as_i64().and_then(|v| u64::try_from(v).ok())),
        Value::Object(map) => map.get("value").and_then(seed_from_value),
        _ => None,
    }
}

fn deserialize_seed<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    seed_from_value(&value).ok_or_else(|| {
        serde::de::Error::custom("seed must be a non-negative integer or {kind, value}")
    })
}

fn data_kind_name(data: &DataArgs) -> &'static str {
    match data {
        DataArgs::SyntheticText(_) => "synthetic_text",
        DataArgs::SyntheticAudio(_) => "synthetic_audio",
        DataArgs::JsonFile(_) => "json_file",
        DataArgs::ParquetFile(_) => "parquet_file",
        DataArgs::TextFile(_) => "text_file",
        DataArgs::CsvFile(_) => "csv_file",
        DataArgs::ArrowFile(_) => "arrow_file",
        DataArgs::TarFile(_) => "tar_file",
        DataArgs::DbFile(_) => "db_file",
        DataArgs::HuggingFace { .. } => "huggingface",
        DataArgs::TraceSynthetic(_) => "trace_synthetic",
        DataArgs::Mooncake(_) => "mooncake",
        DataArgs::Weka(_) => "weka",
        DataArgs::Otel(_) => "otel",
    }
}

/// Optional column selection. Columnar tables use defaults when this is absent.
///
/// `pooling_column_mapper` is a separate embeddings path and is not field binding.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DataColumnMapperArgs {
    /// Map dataset column `prompt` onto the pooling request object.
    #[serde(rename = "pooling_column_mapper")]
    PoolingColumnMapper,
    /// Explicit role-to-column names for a columnar table.
    #[serde(rename = "generative_column_mapper")]
    Generative {
        /// Python-shaped map. Values are a column name or a list of names.
        /// Only the first listed name that exists is used for each known role.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        column_mappings: Option<serde_json::Map<String, Value>>,
    },
}

impl Default for DataColumnMapperArgs {
    fn default() -> Self {
        Self::Generative {
            column_mappings: None,
        }
    }
}

/// In-process stand-in for Python's pytorch loader. Workers and shuffle are ignored.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DataLoaderArgs {
    #[serde(rename = "pytorch")]
    Pytorch {
        /// `-1` (default) yields one pass. A positive count cycles that many graphs.
        #[serde(default = "default_loader_samples")]
        samples: i64,
        #[serde(default)]
        shuffle: bool,
        #[serde(default = "default_num_workers")]
        num_workers: u32,
        #[serde(default = "default_prefetch")]
        prefetch_factor: u32,
        /// Rejected. `prefetch` belongs on `--profile`.
        #[serde(
            default,
            skip_serializing,
            deserialize_with = "reject_loader_min_prefetch"
        )]
        #[allow(dead_code)]
        min_prefetch: (),
        /// Ignored. Kept so existing loader strings still parse.
        #[serde(default = "default_buffer_turns")]
        buffer_turns: u64,
    },
}

impl Default for DataLoaderArgs {
    fn default() -> Self {
        Self::Pytorch {
            samples: default_loader_samples(),
            shuffle: false,
            num_workers: default_num_workers(),
            prefetch_factor: default_prefetch(),
            min_prefetch: (),
            buffer_turns: default_buffer_turns(),
        }
    }
}

fn default_loader_samples() -> i64 {
    -1
}
fn default_num_workers() -> u32 {
    1
}
fn default_prefetch() -> u32 {
    4096
}
fn default_buffer_turns() -> u64 {
    1024
}

impl BenchmarkArgs {
    /// `samples` from `--data-loader`, or `-1` when the loader is omitted.
    pub fn data_samples(&self) -> i64 {
        match self.data_loader.as_deref() {
            Some(DataLoaderArgs::Pytorch { samples, .. }) => *samples,
            _ => -1,
        }
    }

    /// Profile prefetch choice. Omitted is [`MinPrefetch::Auto`].
    pub fn min_prefetch(&self) -> MinPrefetch {
        self.profile.min_prefetch()
    }

    /// Graphs the producer may queue ahead of the cursor. Omitted loader uses 4096.
    pub fn prefetch_factor(&self) -> u32 {
        match self.data_loader.as_deref() {
            Some(DataLoaderArgs::Pytorch {
                prefetch_factor, ..
            }) => *prefetch_factor,
            _ => default_prefetch(),
        }
    }

    /// Cross-field validation that can't be expressed via serde alone: unknown
    /// `kind`s, mismatched dataset shapes, required-but-absent constraint
    /// values, and profile/constraint range checks. Called once a scenario is
    /// fully merged (CLI + config file + overrides), before a run starts.
    pub fn validate(&self) -> Result<(), String> {
        if self.backend.is_raw()
            || self.profile.is_raw()
            || self.tokenizer.is_raw()
            || self.data.is_raw()
            || self.constraints.is_raw()
            || self.outputs.is_raw()
            || self.data_column_mapper.as_ref().is_some_and(|v| v.is_raw())
            || self.data_loader.as_ref().is_some_and(|v| v.is_raw())
        {
            return Err(
                "unsupported kind in this configuration; it can be re-exported but not run".into(),
            );
        }
        if self.metrics.kind != "generative" {
            return Err(format!(
                "unsupported metrics kind '{}'; expected 'generative'",
                self.metrics.kind
            ));
        }
        for (i, output) in self.outputs.iter().enumerate() {
            if matches!(output, OutputArgs::Plot { .. }) {
                return Err(format!(
                    "outputs[{i}]: kind=plot is accepted for Python report loading \
                     but cannot be generated by this port"
                ));
            }
        }
        if self.backend.as_openai().server_history
            && self.backend.as_openai().request_format != RequestFormat::Responses
        {
            return Err(format!(
                "server_history=true is only supported with request_format=/v1/responses. Current request_format: '{}'",
                self.backend.as_openai().request_format
            ));
        }
        if let MultiturnReasoning::Template(template) =
            &self.backend.as_openai().multiturn_reasoning
        {
            if !template.contains("{reasoning}") {
                return Err(format!(
                    "multiturn_reasoning string must contain '{{reasoning}}' placeholder, got: {template:?}"
                ));
            }
        }
        match self.data_column_mapper.as_deref() {
            Some(DataColumnMapperArgs::PoolingColumnMapper) => {
                for d in self.data.iter() {
                    match d {
                        DataArgs::JsonFile(_)
                        | DataArgs::ParquetFile(_)
                        | DataArgs::HuggingFace { .. } => {}
                        _ => {
                            return Err(
                                "pooling_column_mapper requires json_file, parquet_file, or huggingface data"
                                    .into(),
                            );
                        }
                    }
                }
            }
            Some(DataColumnMapperArgs::Generative { .. }) => {
                if self.data.iter().all(|d| !d.is_columnar()) {
                    return Err(
                        "field mapping applies only to columnar datasets (csv, json, parquet, arrow, text, sqlite, or huggingface)"
                            .into(),
                    );
                }
            }
            None => {}
        }
        if self.data.is_empty() {
            return Err("at least one --data source is required".into());
        }
        let mut columnar = false;
        let mut synthetic = false;
        let mut trace = false;
        let mut tar = false;
        for d in self.data.iter() {
            if d.is_columnar() {
                columnar = true;
            } else if d.is_synthetic() {
                synthetic = true;
            } else if d.is_trace() {
                trace = true;
            } else if d.is_tar() {
                tar = true;
            }
        }
        let shapes = [columnar, synthetic, trace, tar]
            .into_iter()
            .filter(|set| *set)
            .count();
        if shapes > 1 {
            return Err("cannot mix columnar datasets with synthetic, trace, or tar data".into());
        }
        for d in self.data.iter() {
            match d {
                DataArgs::SyntheticText(s) => s.validate()?,
                DataArgs::SyntheticAudio(s) => s.validate()?,
                DataArgs::JsonFile(file)
                | DataArgs::ParquetFile(file)
                | DataArgs::TextFile(file)
                | DataArgs::CsvFile(file)
                | DataArgs::ArrowFile(file)
                | DataArgs::TarFile(file)
                    if file.path.is_empty() =>
                {
                    return Err(format!("{} path is required", data_kind_name(d)));
                }
                DataArgs::DbFile(file) if file.uri.is_empty() => {
                    return Err("db_file uri is required".into());
                }
                DataArgs::HuggingFace { source, .. } if source.is_empty() => {
                    return Err("huggingface source is required".into());
                }
                DataArgs::TraceSynthetic(t)
                | DataArgs::Mooncake(MooncakeTraceArgs { trace: t, .. })
                | DataArgs::Weka(WekaTraceArgs { trace: t, .. })
                | DataArgs::Otel(OtelTraceArgs { trace: t, .. }) => {
                    t.validate_filler()?;
                    t.validate_concurrent_sessions()?;
                    if t.max_wait.is_some_and(|value| value <= 0.0) {
                        return Err("trace max_wait must be > 0".into());
                    }
                    if t.max_session_wait.is_some_and(|value| value <= 0.0) {
                        return Err("trace max_session_wait must be > 0".into());
                    }
                    if t.copies < 1 {
                        return Err("trace copies must be >= 1".into());
                    }
                    if t.time_scale <= 0.0 || t.copy_offset < 0.0 {
                        return Err("trace time_scale must be > 0 and copy_offset >= 0".into());
                    }
                }
                DataArgs::JsonFile(_)
                | DataArgs::ParquetFile(_)
                | DataArgs::TextFile(_)
                | DataArgs::CsvFile(_)
                | DataArgs::ArrowFile(_)
                | DataArgs::TarFile(_)
                | DataArgs::DbFile(_)
                | DataArgs::HuggingFace { .. } => {}
            }
        }
        match &*self.profile {
            ProfileArgs::Concurrent { streams, .. } if streams.is_empty() => {
                return Err(
                    "concurrent profile requires streams (via profile or --override)".into(),
                );
            }
            ProfileArgs::Replay { time_scale, .. } if *time_scale <= 0.0 => {
                return Err("replay profile time_scale must be > 0".into());
            }
            ProfileArgs::Constant(args) | ProfileArgs::Poisson(args) => {
                if args.rate.is_empty() {
                    return Err("rate requires at least one value".into());
                }
                if args.rate.iter().any(|r| *r <= 0.0) {
                    return Err("rate values must be > 0".into());
                }
            }
            ProfileArgs::Sweep { sweep_size, .. } if *sweep_size < 2 => {
                return Err("sweep_size must be >= 2".into());
            }
            ProfileArgs::Goodput {
                target_attainment,
                initial_streams,
                max_streams,
                tolerance,
                confidence,
                ..
            } => {
                if self.metrics.slo.is_none() {
                    return Err(
                        "the goodput profile requires latency objectives on --metrics \
                         (for example slo.ttft_ms)"
                            .into(),
                    );
                }
                if !(0.0 < *target_attainment && *target_attainment < 1.0) {
                    return Err("goodput target_attainment must satisfy 0 < value < 1".into());
                }
                if *initial_streams > *max_streams {
                    return Err(format!(
                        "initial_streams ({initial_streams}) must not exceed max_streams ({max_streams})"
                    ));
                }
                if !(0.0 < *tolerance && *tolerance <= 1.0) {
                    return Err("goodput tolerance must satisfy 0 < value <= 1".into());
                }
                if !(0.5..=0.999).contains(confidence) {
                    return Err("goodput confidence must be in [0.5, 0.999]".into());
                }
            }
            ProfileArgs::Knee(args) => {
                if args.points_each_side == 0 || args.max_step == 0 {
                    return Err("knee points_each_side and max_step must be > 0".into());
                }
                if let Some(streams) = &args.initial_streams {
                    if args.min_streams.is_some()
                        || args.max_streams.is_some()
                        || args.count.is_some()
                    {
                        return Err(
                            "Choose either initial_streams or min_streams, max_streams, \
                             and count"
                                .into(),
                        );
                    }
                    if streams.len() < 5 {
                        return Err(format!(
                            "knee initial_streams requires at least 5 points, got {}",
                            streams.len()
                        ));
                    }
                    if streams.contains(&0) {
                        return Err(
                            "knee initial_streams must contain only positive integers".into()
                        );
                    }
                    if streams.len()
                        != streams
                            .iter()
                            .collect::<std::collections::HashSet<_>>()
                            .len()
                    {
                        return Err("Knee detection requires distinct concurrency points".into());
                    }
                    if streams.windows(2).any(|pair| pair[0] > pair[1]) {
                        return Err("Knee detection requires increasing concurrency points".into());
                    }
                } else {
                    let (Some(min), Some(max), Some(count)) =
                        (args.min_streams, args.max_streams, args.count)
                    else {
                        return Err(
                            "Provide initial_streams or all of min_streams, max_streams, \
                             and count"
                                .into(),
                        );
                    };
                    if min == 0 || max == 0 {
                        return Err("knee min_streams and max_streams must be > 0".into());
                    }
                    if min >= max {
                        return Err("max_streams must be greater than min_streams".into());
                    }
                    if count < 5 {
                        return Err("knee count must be >= 5".into());
                    }
                    if max - min < count - 1 {
                        return Err("The min_streams to max_streams range cannot provide count \
                             distinct integer concurrency points"
                            .into());
                    }
                }
            }
            ProfileArgs::Users(args) => {
                if args.users.is_empty() {
                    return Err("users profile requires users (via profile or --override)".into());
                }
                if args.users.contains(&0) {
                    return Err("users values must be positive integers".into());
                }
                if args.rampup_duration.is_some_and(|v| v < 0.0) {
                    return Err("users rampup_duration must be >= 0".into());
                }
            }
            _ => {}
        }
        for (i, c) in self.constraints.iter().enumerate() {
            // An empty `List` would otherwise panic later in `ConstraintValue::at`.
            let empty_list = match c {
                ConstraintArgs::MaxRequests { count: Some(v), .. }
                | ConstraintArgs::MinRequests { count: Some(v), .. }
                | ConstraintArgs::MaxErrors { count: Some(v), .. } => v.is_empty_list(),
                ConstraintArgs::MaxDuration {
                    seconds: Some(v), ..
                } => v.is_empty_list(),
                ConstraintArgs::MaxErrorRate { rate: Some(v), .. }
                | ConstraintArgs::MaxGlobalErrorRate { rate: Some(v), .. } => v.is_empty_list(),
                _ => false,
            };
            if empty_list {
                return Err(format!("constraints[{i}]: value list must not be empty"));
            }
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
                ConstraintArgs::MinRequests { count: None, .. } => {
                    return Err(format!(
                        "constraints[{i}]: min_requests.count is required \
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Sweep rows are synchronous, throughput, then the async strategy type.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn sweep_strategy_types_lead_with_sync_and_throughput() {
        let constant: ProfileArgs =
            serde_json::from_str(r#"{"kind":"sweep","sweep_size":10}"#).unwrap();
        let types = constant.strategy_types();
        assert_eq!(types.len(), constant.planned_strategy_count());
        assert_eq!(types[0], "synchronous");
        assert_eq!(types[1], "throughput");
        assert!(types[2..].iter().all(|t| t == "constant"));
        assert_eq!(types.len(), 10);

        let poisson: ProfileArgs =
            serde_json::from_str(r#"{"kind":"sweep","sweep_size":4,"strategy_type":"poisson"}"#)
                .unwrap();
        assert_eq!(
            poisson.strategy_types(),
            vec![
                "synchronous".to_string(),
                "throughput".to_string(),
                "poisson".to_string(),
                "poisson".to_string(),
            ]
        );
    }

    fn knee_profile(value: Value) -> ProfileArgs {
        serde_json::from_value(value).unwrap()
    }

    fn knee_benchmark(value: Value) -> BenchmarkArgs {
        let mut args = minimal_benchmark();
        args.profile = Lenient::known(knee_profile(value));
        args
    }

    /// Explicit and generated knee points match Python's `KneeProfileArgs`.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn knee_profile_resolves_python_initial_streams() {
        let explicit = knee_benchmark(serde_json::json!({
            "kind": "knee",
            "initial_streams": [1, 5, 10, 20, 40, 80, 160],
        }));
        assert!(explicit.validate().is_ok());
        let profile = &explicit.profile.known;
        let ProfileArgs::Knee(args) = profile else {
            panic!("expected knee");
        };
        assert_eq!(
            args.resolved_initial_streams(),
            vec![1, 5, 10, 20, 40, 80, 160]
        );
        assert_eq!(profile.planned_strategy_count(), 7);
        assert_eq!(profile.strategy_types(), vec!["concurrent".to_string(); 7]);
        assert_eq!(profile.streams_list(), vec![1, 5, 10, 20, 40, 80, 160]);

        let generated = knee_benchmark(serde_json::json!({
            "kind": "knee",
            "min_streams": 1,
            "max_streams": 9,
            "count": 5,
        }));
        assert!(generated.validate().is_ok());
        let ProfileArgs::Knee(args) = &generated.profile.known else {
            panic!("expected knee");
        };
        assert_eq!(args.resolved_initial_streams(), vec![1, 3, 5, 7, 9]);

        let narrow = knee_benchmark(serde_json::json!({
            "kind": "knee",
            "min_streams": 1,
            "max_streams": 10,
            "count": 7,
        }));
        assert!(narrow.validate().is_ok());
        let ProfileArgs::Knee(args) = &narrow.profile.known else {
            panic!("expected knee");
        };
        assert_eq!(args.resolved_initial_streams(), vec![1, 3, 4, 6, 7, 9, 10]);
    }

    /// Pydantic-style numeric strings and integral floats are accepted.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn knee_profile_accepts_lax_integer_inputs() {
        let profile = knee_benchmark(serde_json::json!({
            "kind": "knee",
            "initial_streams": ["1", "2", "5", "25", "50"],
        }));
        assert!(profile.validate().is_ok());
        let ProfileArgs::Knee(args) = &profile.profile.known else {
            panic!("expected knee");
        };
        assert_eq!(args.resolved_initial_streams(), vec![1, 2, 5, 25, 50]);

        let profile = knee_benchmark(serde_json::json!({
            "kind": "knee",
            "min_streams": "1",
            "max_streams": 9.0,
            "count": "5",
            "points_each_side": "3",
            "max_step": 2.0,
        }));
        assert!(profile.validate().is_ok());
        let ProfileArgs::Knee(args) = &profile.profile.known else {
            panic!("expected knee");
        };
        assert_eq!(args.resolved_initial_streams(), vec![1, 3, 5, 7, 9]);
        assert_eq!(args.points_each_side, 3);
        assert_eq!(args.max_step, 2);
    }

    /// Invalid knee concurrency configurations are rejected like Python.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn knee_profile_rejects_invalid_initial_points() {
        let invalid = [
            serde_json::json!({"kind": "knee"}),
            serde_json::json!({"kind": "knee", "initial_streams": []}),
            serde_json::json!({"kind": "knee", "initial_streams": [1, 2, 5, 25]}),
            serde_json::json!({"kind": "knee", "initial_streams": [1, 2, 5, 5, 25]}),
            serde_json::json!({"kind": "knee", "initial_streams": [1, 5, 2, 25, 50]}),
            serde_json::json!({"kind": "knee", "initial_streams": [0, 1, 2, 5, 25]}),
            serde_json::json!({"kind": "knee", "initial_streams": [-1, 1, 2, 5, 25]}),
            serde_json::json!({"kind": "knee", "initial_streams": [1.5, 1, 2, 5, 25]}),
            serde_json::json!({"kind": "knee", "initial_streams": "[1,2,5,25,50]"}),
            serde_json::json!({"kind": "knee", "min_streams": 1, "max_streams": 9}),
            serde_json::json!({
                "kind": "knee", "min_streams": 9, "max_streams": 1, "count": 5,
            }),
            serde_json::json!({
                "kind": "knee", "min_streams": 1, "max_streams": 4, "count": 5,
            }),
            serde_json::json!({
                "kind": "knee", "min_streams": 1, "max_streams": 9, "count": 4,
            }),
            serde_json::json!({
                "kind": "knee",
                "initial_streams": [1, 2, 5, 25, 50],
                "min_streams": 1,
                "max_streams": 9,
                "count": 5,
            }),
        ];
        for value in invalid {
            let rejected = match serde_json::from_value::<ProfileArgs>(value.clone()) {
                Ok(profile) => {
                    let mut args = minimal_benchmark();
                    args.profile = Lenient::known(profile);
                    args.validate().is_err()
                }
                Err(_) => true,
            };
            assert!(rejected, "expected rejection for {value}");
        }
    }

    /// Knee reports use Python's field names and count adaptive rows.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn knee_profile_serializes_python_shape() {
        let profile = knee_profile(serde_json::json!({
            "kind": "knee",
            "initial_streams": [1, 2, 5, 25, 50],
            "adaptive": true,
            "points_each_side": 3,
            "max_step": 2,
        }));
        let serialized = serde_json::to_value(&profile).unwrap();
        assert_eq!(
            serialized["initial_streams"],
            serde_json::json!([1, 2, 5, 25, 50])
        );
        assert!(serialized.get("streams").is_none());
        assert_eq!(serialized["adaptive"], true);
        // Five initial points plus the largest 2 * 3 + 1 refinement grid.
        assert_eq!(profile.planned_strategy_count(), 12);
        assert_eq!(profile.strategy_types().len(), 12);
    }

    /// Corpus filler requires a path, and a path is rejected for other kinds.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn corpus_filler_path_is_required() {
        let missing: SyntheticTextDataArgs = serde_json::from_str(
            r#"{"kind":"synthetic_text","prompt_tokens":8,"filler":"corpus"}"#,
        )
        .unwrap();
        assert!(missing.validate().is_err());
        let extra: SyntheticTextDataArgs = serde_json::from_str(
            r#"{"kind":"synthetic_text","prompt_tokens":8,"filler":"zipf","filler_path":"words.txt"}"#,
        )
        .unwrap();
        assert!(extra.validate().is_err());
        let omitted: SyntheticTextDataArgs =
            serde_json::from_str(r#"{"kind":"synthetic_text","prompt_tokens":8}"#).unwrap();
        assert!(omitted.validate().is_ok());
        assert_eq!(omitted.filler, FillerKind::Zipf);
        let encoded = serde_json::to_value(&omitted).unwrap();
        assert!(encoded.get("filler").is_none());
    }

    /// Profiles accept start, scheduled, all, and counts at or above -1.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn profile_prefetch_accepts_modes_and_counts() {
        let start: ProfileArgs =
            serde_json::from_str(r#"{"kind":"replay","prefetch":"start"}"#).unwrap();
        assert_eq!(start.min_prefetch(), MinPrefetch::Start);
        let window: ProfileArgs =
            serde_json::from_str(r#"{"kind":"concurrent","streams":1,"prefetch":"scheduled"}"#)
                .unwrap();
        assert_eq!(window.min_prefetch(), MinPrefetch::Scheduled);
        assert!(serde_json::from_str::<ProfileArgs>(
            r#"{"kind":"synchronous","prefetch":"timeframe"}"#
        )
        .is_err());
        let count: ProfileArgs =
            serde_json::from_str(r#"{"kind":"synchronous","prefetch":3}"#).unwrap();
        assert_eq!(count.min_prefetch(), MinPrefetch::Count(3));
        let all: ProfileArgs =
            serde_json::from_str(r#"{"kind":"synchronous","prefetch":-1}"#).unwrap();
        assert_eq!(all.min_prefetch(), MinPrefetch::Count(-1));
        let named_all: ProfileArgs =
            serde_json::from_str(r#"{"kind":"synchronous","prefetch":"all"}"#).unwrap();
        assert_eq!(named_all.min_prefetch(), MinPrefetch::Count(-1));
        let omitted: ProfileArgs = serde_json::from_str(r#"{"kind":"synchronous"}"#).unwrap();
        assert_eq!(omitted.min_prefetch(), MinPrefetch::Auto);
        assert!(
            serde_json::from_str::<ProfileArgs>(r#"{"kind":"synchronous","prefetch":-2}"#).is_err()
        );
        assert!(serde_json::from_str::<ProfileArgs>(
            r#"{"kind":"synchronous","prefetch":"everything"}"#
        )
        .is_err());
    }

    /// The data loader no longer accepts min_prefetch.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn loader_min_prefetch_points_at_the_profile() {
        let err = serde_json::from_str::<DataLoaderArgs>(r#"{"kind":"pytorch","min_prefetch":-1}"#)
            .unwrap_err();
        assert!(err.to_string().contains("--profile"));
    }

    fn minimal_benchmark() -> BenchmarkArgs {
        serde_json::from_value(serde_json::json!({
            "backend": {"kind": "openai_http", "target": "http://localhost:8000"},
            "profile": {"kind": "synchronous"},
            "data": [{"kind": "synthetic_text", "prompt_tokens": 8}],
        }))
        .unwrap()
    }

    /// Unsupported metrics and plot outputs fail validation before a run.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn validates_metrics_and_plot_outputs() {
        let mut args = minimal_benchmark();
        assert!(args.validate().is_ok());
        args.metrics.kind = "typo".into();
        assert!(args.validate().unwrap_err().contains("metrics kind"));
        args.metrics.kind = "generative".into();
        args.outputs = LenientList::known(vec![OutputArgs::Plot {
            path: "benchmarks.png".into(),
        }]);
        assert!(args.validate().unwrap_err().contains("plot"));
    }

    /// Negative seeds are rejected rather than wrapping to a huge integer.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn negative_seed_is_rejected() {
        let base = serde_json::json!({
            "backend": {"kind": "openai_http", "target": "http://localhost:8000"},
            "profile": {"kind": "synchronous"},
            "data": [{"kind": "synthetic_text", "prompt_tokens": 8}],
        });
        let mut bare = base.clone();
        bare["seed"] = serde_json::json!(-1);
        assert!(serde_json::from_value::<BenchmarkArgs>(bare).is_err());
        let mut wrapped = base.clone();
        wrapped["seed"] = serde_json::json!({"kind": "static", "value": -1});
        assert!(serde_json::from_value::<BenchmarkArgs>(wrapped).is_err());
        let mut ok = base;
        ok["seed"] = serde_json::json!(42);
        assert_eq!(
            serde_json::from_value::<BenchmarkArgs>(ok).unwrap().seed,
            42
        );
    }

    /// `ConstraintValue::at` clamps and returns `None` for empty lists.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn constraint_value_at_is_non_panicking() {
        let empty: ConstraintValue<u64> = ConstraintValue::List(vec![]);
        assert_eq!(empty.at(3), None);
        let list: ConstraintValue<u64> = ConstraintValue::List(vec![1, 2]);
        assert_eq!(list.at(5), Some(2));
        assert_eq!(ConstraintValue::Scalar(7u64).at(0), Some(7));
    }
}
