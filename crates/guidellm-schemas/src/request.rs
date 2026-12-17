use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

/// How much conversational context flows through a DAG edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HistoryContext {
    New,
    Last,
    #[default]
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TurnType {
    #[default]
    Standard,
    ClientToolCall,
    ToolResponseInjection,
    ServerToolCall,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UsageMetrics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_words: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_characters: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    /// Aggregate token total used only when no per-modality counts exist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unclassified_total_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_samples: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    /// Output tokens on a tool-only completion (no assistant text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_tokens: Option<u64>,
    /// Output tokens when the completion has both text and tool calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixed_content_tool_tokens: Option<u64>,
    /// Tool calls in the completion, whether or not text is also present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_count: Option<u64>,
}

/// Placeholder tool result when a dataset does not supply one.
pub const DEFAULT_SYNTHETIC_TOOL_RESPONSE: &str = "{\"status\": \"ok\"}";

/// `ignore_stop` sets this on [`RequestInfo::error`] so the scheduler aborts
/// without marking the request errored.
pub const TOOL_CALL_MISSING_STOP: &str = "tool_call_missing_stop";

fn default_tool_type() -> String {
    "function".into()
}

/// OpenAI function payload inside a tool call. `arguments` is a JSON string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

/// One assistant tool call, matching the chat-completions wire shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(rename = "type", default = "default_tool_type")]
    pub type_: String,
    pub function: ToolCallFunction,
}

/// Tool-role message sent on an injection turn, kept for later history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolResultMessage {
    pub tool_call_id: String,
    pub content: String,
}

/// Placeholder schema used when a tool turn has no recorded definitions.
pub fn default_synthetic_tools() -> Vec<Value> {
    vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_data",
            "description": "Retrieve data from the system",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The query"}
                },
                "required": ["query"]
            }
        }
    })]
}

impl UsageMetrics {
    /// Build text-only usage from a known token count (synthetic datasets).
    pub fn from_text_tokens(tokens: u64) -> Self {
        Self {
            text_tokens: Some(tokens),
            total_tokens: Some(tokens),
            ..Default::default()
        }
    }

    /// Sum known modality tokens; fall back to the unclassified aggregate.
    ///
    /// Mirrors upstream `UsageMetrics.total_tokens`: a known zero wins, and a
    /// stored aggregate is only used when there are no modality counts.
    pub fn known_total_tokens(&self) -> Option<u64> {
        let known = [
            self.text_tokens,
            self.image_tokens,
            self.video_tokens,
            self.audio_tokens,
        ];
        if known.iter().any(Option::is_some) {
            return Some(known.into_iter().flatten().sum());
        }
        self.unclassified_total_tokens.or(self.total_tokens)
    }

    /// Accumulate input audio samples/duration/bytes from one audio input.
    pub fn add_audio_metrics(&mut self, audio: &crate::AudioInput) {
        if let Some(samples) = audio.audio_samples {
            self.audio_samples = Some(self.audio_samples.unwrap_or(0).saturating_add(samples));
        }
        if let Some(seconds) = audio.audio_seconds {
            self.audio_seconds = Some(self.audio_seconds.unwrap_or(0.0) + seconds);
        }
        if let Some(bytes) = audio.audio_bytes {
            self.audio_bytes = Some(self.audio_bytes.unwrap_or(0).saturating_add(bytes));
        }
    }

    /// Overlay fields set on `other` onto `self` (`other` wins when present).
    /// Used to merge a backend-reported usage onto an estimated one.
    pub fn merge_prefer_other(&mut self, other: &UsageMetrics) {
        if other.text_tokens.is_some() {
            self.text_tokens = other.text_tokens;
        }
        if other.text_words.is_some() {
            self.text_words = other.text_words;
        }
        if other.text_characters.is_some() {
            self.text_characters = other.text_characters;
        }
        if other.image_tokens.is_some() {
            self.image_tokens = other.image_tokens;
        }
        if other.audio_tokens.is_some() {
            self.audio_tokens = other.audio_tokens;
        }
        if other.video_tokens.is_some() {
            self.video_tokens = other.video_tokens;
        }
        if other.audio_samples.is_some() {
            self.audio_samples = other.audio_samples;
        }
        if other.audio_seconds.is_some() {
            self.audio_seconds = other.audio_seconds;
        }
        if other.audio_bytes.is_some() {
            self.audio_bytes = other.audio_bytes;
        }
        if other.total_tokens.is_some() {
            self.total_tokens = other.total_tokens;
        }
        if other.unclassified_total_tokens.is_some() {
            self.unclassified_total_tokens = other.unclassified_total_tokens;
        }
        if other.cached_tokens.is_some() {
            self.cached_tokens = other.cached_tokens;
        }
        if other.tool_call_tokens.is_some() {
            self.tool_call_tokens = other.tool_call_tokens;
        }
        if other.mixed_content_tool_tokens.is_some() {
            self.mixed_content_tool_tokens = other.mixed_content_tool_tokens;
        }
        if other.tool_call_count.is_some() {
            self.tool_call_count = other.tool_call_count;
        }
        if self.total_tokens.is_none() {
            self.total_tokens = self.known_total_tokens();
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GenerationRequestArguments {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headers: Option<serde_json::Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<serde_json::Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files: Option<serde_json::Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<serde_json::Map<String, Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationRequest {
    #[serde(default = "new_request_id")]
    pub request_id: String,
    #[serde(default)]
    pub turn_type: TurnType,
    #[serde(default)]
    pub arguments: GenerationRequestArguments,
    #[serde(default)]
    pub input_metrics: UsageMetrics,
    #[serde(default)]
    pub output_metrics: UsageMetrics,
    /// User-facing prompt text for this turn (new content, not full history).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Optional system/prefix content for the first turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
    /// Full chat messages. When set, the HTTP backend sends these instead of
    /// synthesizing a single user turn from `text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<Value>>,
    /// Local DAG step. Not sent to the backend.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub skip_backend: bool,
    /// Chat-completions tool definitions for this turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    /// `"required"` or `"auto"` when this turn should emit tool calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<String>,
    /// Mock tool results for an injection turn, one string per expected call.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_responses: Vec<String>,
    /// vLLM `/pooling` object (`data` plus optional `priority`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pooling: Option<Value>,
    /// Audio inputs for this turn (voice-clone reference audio or chat
    /// `input_audio` parts). Not serialized; the backend derives wire base64.
    #[serde(skip)]
    pub audio: Vec<crate::AudioInput>,
    /// Reference transcript paired with voice-clone audio.
    #[serde(skip)]
    pub ref_text: Option<String>,
}

fn new_request_id() -> String {
    Uuid::new_v4().to_string()
}

impl GenerationRequest {
    /// Build a standard single-turn text request with an estimated token budget.
    pub fn new(text: impl Into<String>, prompt_tokens: u64, output_tokens: Option<u64>) -> Self {
        let text = text.into();
        let mut input_metrics = UsageMetrics::from_text_tokens(prompt_tokens);
        if !text.is_empty() {
            input_metrics.text_words = Some(text.split_whitespace().count() as u64);
            input_metrics.text_characters = Some(text.chars().count() as u64);
        }
        Self {
            request_id: new_request_id(),
            turn_type: TurnType::Standard,
            arguments: GenerationRequestArguments::default(),
            input_metrics,
            output_metrics: output_tokens
                .map(UsageMetrics::from_text_tokens)
                .unwrap_or_default(),
            text: Some(text),
            prefix: None,
            messages: None,
            skip_backend: false,
            tools: None,
            tool_choice: None,
            tool_responses: Vec::new(),
            pooling: None,
            audio: Vec::new(),
            ref_text: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RequestSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_timestamp: Option<f64>,
    /// Delay before requeueing the conversation. Trace datasets derive it from
    /// recorded timestamps and durations by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requeue_delay: Option<f64>,
    /// Recorded request duration from the trace, in the same units as
    /// `relative_timestamp`. Missing means idle-gap treats the request as instantaneous.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_duration: Option<f64>,
    /// Idle time after the predecessor finished, from the trace (`think_time`).
    /// When set, idle-gap uses this instead of `relative_timestamp` minus duration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_time: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RequestTimings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targeted_start: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dequeued: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduled_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolve_start: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_start: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_request_iteration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_token_iteration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_audio_iteration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_audio_iteration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_token_iteration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_token_iteration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_request_iteration: Option<f64>,
    #[serde(default)]
    pub request_iterations: u64,
    #[serde(default)]
    pub token_iterations: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_end: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolve_end: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finalized: Option<f64>,
    /// When the last predecessor finished, excluding think time (`requeue_delay`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predecessor_completed: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RequestStatus {
    #[default]
    Pending,
    Queued,
    InProgress,
    Completed,
    Errored,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestInfo {
    #[serde(default = "new_request_id")]
    pub request_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub history_len: u64,
    #[serde(default)]
    pub turn_index: u64,
    /// Index of this node in the conversation graph's topological order.
    #[serde(default)]
    pub preceding_nodes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub parent_node_ids: Vec<String>,
    #[serde(default)]
    pub status: RequestStatus,
    /// Python uses an int worker rank; keep -1 for single-process Rust.
    #[serde(default = "default_scheduler_node_id")]
    pub scheduler_node_id: i64,
    #[serde(default = "default_scheduler_process_id")]
    pub scheduler_process_id: i64,
    #[serde(default = "default_scheduler_start_time")]
    pub scheduler_start_time: f64,
    #[serde(default)]
    pub timings: RequestTimings,
    #[serde(default)]
    pub settings: RequestSettings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub traceback: Option<String>,
    /// Filled before serialize to match Python computed fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<f64>,
}

fn default_scheduler_node_id() -> i64 {
    -1
}
fn default_scheduler_process_id() -> i64 {
    0
}
fn default_scheduler_start_time() -> f64 {
    -1.0
}

impl Default for RequestInfo {
    fn default() -> Self {
        Self {
            request_id: new_request_id(),
            conversation_id: None,
            history_len: 0,
            turn_index: 0,
            preceding_nodes: 0,
            node_id: None,
            agent_id: None,
            parent_node_ids: Vec::new(),
            status: RequestStatus::Pending,
            scheduler_node_id: -1,
            scheduler_process_id: 0,
            scheduler_start_time: -1.0,
            timings: RequestTimings::default(),
            settings: RequestSettings::default(),
            error: None,
            traceback: None,
            started_at: None,
            completed_at: None,
        }
    }
}

impl RequestInfo {
    /// Fresh scheduling info for a conversation-graph node, prior to dispatch.
    pub fn new_for_node(node_id: impl Into<String>) -> Self {
        let node_id = node_id.into();
        Self {
            node_id: Some(node_id),
            ..Default::default()
        }
    }
}
