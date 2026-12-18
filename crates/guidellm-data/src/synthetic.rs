//! Synthetic text → ConversationGraph (DAG), prioritizing branches over flattened turns.

use guidellm_config::{BranchSpec, DataArgs, SyntheticTextDataArgs};
use guidellm_schemas::{
    ConversationGraph, ConversationGraphData, ConversationParentRef, ConversationTurnData,
    GenerationRequest, HistoryContext, RequestSettings, TurnType, DEFAULT_SYNTHETIC_TOOL_RESPONSE,
};
use std::sync::Arc;

use crate::trace::prompt::HashPromptBuilder;
use guidellm_tokenizer::Tokenizer;
use serde_json::{json, Map, Value};
use thiserror::Error;
use tracing::debug;
use uuid::Uuid;

use crate::filler::{open_filler, FakerBudget, Filler};
use crate::{sample_optional_delay, IntegerRangeSampler};

#[derive(Debug, Error)]
pub enum DataError {
    #[error("{0}")]
    Message(String),
    /// Typed producer error retained by the shared feed and surfaced to the
    /// cursor, so a background dataset failure is not mistaken for exhaustion.
    #[error("{0}")]
    Feed(Arc<DataError>),
    #[error(transparent)]
    Tokenizer(#[from] guidellm_tokenizer::TokenizerError),
    #[error(transparent)]
    Graph(#[from] guidellm_schemas::GraphError),
}

/// Produces one deterministic [`ConversationGraph`] per call to [`Self::next_graph`],
/// built entirely from token-count distributions (no backing dataset). Each
/// graph may contain a linear "main" chain plus branch sub-chains and
/// tool-call/injection turns, depending on `config`.
pub struct SyntheticTextGenerator {
    config: SyntheticTextDataArgs,
    tokenizer: Arc<dyn Tokenizer>,
    seed: u64,
    /// Incremented per graph; mixed into per-field RNG seeds so each generated
    /// conversation is distinct but reproducible for a given `seed`.
    iteration: u64,
    filler: Box<dyn Filler>,
}

impl SyntheticTextGenerator {
    pub fn new(
        config: SyntheticTextDataArgs,
        tokenizer: Arc<dyn Tokenizer>,
        seed: u64,
    ) -> Result<Self, DataError> {
        config.validate().map_err(DataError::Message)?;
        let filler = open_filler(
            config.filler,
            config.filler_path.as_deref(),
            seed,
            FakerBudget::Synthetic,
        )?;
        Ok(Self {
            config,
            tokenizer,
            seed,
            iteration: 0,
            filler,
        })
    }

    pub fn from_data_args(
        data: &DataArgs,
        tokenizer: Arc<dyn Tokenizer>,
        seed: u64,
    ) -> Result<Self, DataError> {
        match data {
            DataArgs::SyntheticText(cfg) => Self::new(cfg.clone(), tokenizer, seed),
            _ => Err(DataError::Message(
                "synthetic generator only accepts kind=synthetic_text".into(),
            )),
        }
    }

    /// Generate the next conversation graph with exact token-sized prompts.
    pub fn next_graph(&mut self) -> Result<ConversationGraph, DataError> {
        self.iteration += 1;
        // Python seeds the graph faker before incrementing `iteration_count`.
        self.filler.reseed(self.seed + self.iteration - 1);
        let graph_data = self.create_conversation_graph_data(self.iteration)?;
        let ConversationGraphData { graph_id, turns } = graph_data;
        let turns = finalize_turns(turns)?;
        ConversationGraph::from_turns(graph_id, turns).map_err(Into::into)
    }

    /// Build one conversation's interchange-level turn data (not yet a
    /// finalized [`GenerationRequest`] graph): samples token counts for the
    /// main chain and each branch, inserts tool-call/injection turns where
    /// configured, and wires up parent references.
    fn create_conversation_graph_data(
        &mut self,
        samples_count: u64,
    ) -> Result<ConversationGraphData, DataError> {
        let mut prompt_sampler = IntegerRangeSampler::new(
            self.config.prompt_tokens,
            self.config.prompt_tokens_stdev,
            self.config.prompt_tokens_min,
            self.config.prompt_tokens_max,
            self.seed + samples_count * 3,
        );
        let mut output_sampler = self.config.output_tokens.map(|avg| {
            IntegerRangeSampler::new(
                avg,
                self.config.output_tokens_stdev,
                self.config.output_tokens_min,
                self.config.output_tokens_max,
                self.seed + samples_count * 3 + 1,
            )
        });
        let mut first_prompt = self.config.first_prompt_tokens.map(|avg| {
            IntegerRangeSampler::new(
                avg,
                self.config.first_prompt_tokens_stdev,
                self.config.first_prompt_tokens_min,
                self.config.first_prompt_tokens_max,
                self.seed + 100,
            )
        });
        let mut first_output = self.config.first_output_tokens.map(|avg| {
            IntegerRangeSampler::new(
                avg,
                self.config.first_output_tokens_stdev,
                self.config.first_output_tokens_min,
                self.config.first_output_tokens_max,
                self.seed + 101,
            )
        });

        let delay = sample_optional_delay(
            self.config.delay,
            self.config.delay_stdev,
            self.config.delay_min,
            self.config.delay_max,
            self.seed + samples_count,
        );
        let turn_settings = delay.map(|d| RequestSettings {
            requeue_delay: Some(d),
            relative_timestamp: None,
            trace_duration: None,
            think_time: None,
        });

        let mut tool_response_sampler = self.config.tool_response_tokens.map(|avg| {
            IntegerRangeSampler::new(
                avg,
                self.config.tool_response_tokens_stdev,
                self.config.tool_response_tokens_min,
                self.config.tool_response_tokens_max,
                self.seed + samples_count * 3 + 2,
            )
        });
        let (client_tools, server_tools) = self
            .config
            .resolved_tool_turns()
            .map_err(DataError::Message)?;
        let tool_defs = resolve_tool_defs(self.config.tools.as_ref());

        let mut turns = Vec::new();
        let mut prev_main: Option<String> = None;

        for turn_idx in 0..self.config.turns {
            let mut parents = Vec::new();
            if let Some(prev) = &prev_main {
                parents.push(ConversationParentRef {
                    parent_node_id: prev.clone(),
                    history_context: HistoryContext::Full,
                });
            }
            for (b_idx, branch) in self.config.branches.iter().enumerate() {
                if branch.at_turn + branch.merge_after == turn_idx {
                    parents.push(ConversationParentRef {
                        parent_node_id: format!("branch_{b_idx}_{}", branch.turns - 1),
                        history_context: HistoryContext::Last,
                    });
                }
            }

            let prompt_tokens =
                sample_turn_tokens(turn_idx, &mut prompt_sampler, &mut first_prompt)
                    .ok_or_else(|| DataError::Message("prompt sampler empty".into()))?;
            let output_tokens =
                sample_turn_tokens_opt(turn_idx, output_sampler.as_mut(), first_output.as_mut());

            let unique = format!("{} {samples_count} m{turn_idx} ", self.iteration);
            let text = create_prompt(
                self.tokenizer.as_ref(),
                prompt_tokens as usize,
                &unique,
                self.filler.as_mut(),
            )?;

            let node_id = format!("main_{turn_idx}");
            let mut columns = Map::new();
            columns.insert("text_column".into(), json!([text]));
            columns.insert("prompt_tokens_count_column".into(), json!([prompt_tokens]));

            if client_tools.contains(&turn_idx) {
                // The tool-call turn is length-unconstrained. The planned
                // output budget moves onto the injection that follows.
                columns.insert("turn_type_column".into(), json!(["client_tool_call"]));
                columns.insert("tools_column".into(), Value::Array(tool_defs.clone()));
                columns.insert("tool_choice_column".into(), json!(["required"]));
                turns.push(ConversationTurnData {
                    node_id: node_id.clone(),
                    agent_id: "default".into(),
                    parents,
                    columns,
                    settings: turn_settings.clone(),
                });
                let response = tool_response_text(
                    self.tokenizer.as_ref(),
                    tool_response_sampler.as_mut(),
                    self.filler.as_mut(),
                )?;
                let mut injection = Map::new();
                injection.insert("text_column".into(), json!([""]));
                injection.insert(
                    "turn_type_column".into(),
                    json!(["tool_response_injection"]),
                );
                injection.insert("tool_response_column".into(), json!([response]));
                if let Some(out) = output_tokens {
                    injection.insert("output_tokens_count_column".into(), json!([out]));
                }
                let injection_id = format!("{node_id}_tool");
                turns.push(ConversationTurnData {
                    node_id: injection_id.clone(),
                    agent_id: "default".into(),
                    parents: vec![ConversationParentRef {
                        parent_node_id: node_id,
                        history_context: HistoryContext::Full,
                    }],
                    columns: injection,
                    settings: turn_settings.clone(),
                });
                prev_main = Some(injection_id);
            } else {
                if server_tools.contains(&turn_idx) {
                    columns.insert("turn_type_column".into(), json!(["server_tool_call"]));
                }
                if let Some(out) = output_tokens {
                    columns.insert("output_tokens_count_column".into(), json!([out]));
                }
                turns.push(ConversationTurnData {
                    node_id: node_id.clone(),
                    agent_id: "default".into(),
                    parents,
                    columns,
                    settings: turn_settings.clone(),
                });
                prev_main = Some(node_id);
            }
        }

        let branches = self.config.branches.clone();
        let seed = self.seed;
        let iteration = self.iteration;
        let tokenizer = Arc::clone(&self.tokenizer);
        for (b_idx, branch) in branches.iter().enumerate() {
            Self::append_branch_turns(
                tokenizer.as_ref(),
                seed,
                iteration,
                &mut turns,
                b_idx,
                branch,
                samples_count,
                &mut prompt_sampler,
                output_sampler.as_mut(),
                first_prompt.as_mut(),
                first_output.as_mut(),
                self.filler.as_mut(),
            )?;
        }

        debug!(
            turns = turns.len(),
            branches = self.config.branches.len(),
            "built synthetic conversation graph data"
        );

        Ok(ConversationGraphData {
            graph_id: Some(Uuid::new_v4().to_string()),
            turns,
        })
    }

    /// Append one branch's turns onto `turns`. The branch's first turn parents
    /// off the main chain at `branch.at_turn` with `HistoryContext::New` (fresh
    /// sub-conversation); later branch turns chain to each other with `Full`.
    #[allow(clippy::too_many_arguments)]
    fn append_branch_turns(
        tokenizer: &dyn Tokenizer,
        seed: u64,
        iteration: u64,
        turns: &mut Vec<ConversationTurnData>,
        b_idx: usize,
        branch: &BranchSpec,
        samples_count: u64,
        prompt_sampler: &mut IntegerRangeSampler,
        mut output_sampler: Option<&mut IntegerRangeSampler>,
        mut parent_first_prompt: Option<&mut IntegerRangeSampler>,
        mut parent_first_output: Option<&mut IntegerRangeSampler>,
        filler: &mut dyn Filler,
    ) -> Result<(), DataError> {
        let mut branch_first_prompt = branch.first_prompt_tokens.map(|avg| {
            IntegerRangeSampler::new(
                avg,
                branch.first_prompt_tokens_stdev,
                branch.first_prompt_tokens_min,
                branch.first_prompt_tokens_max,
                seed + 10 + b_idx as u64 * 2,
            )
        });
        let mut branch_first_output = branch.first_output_tokens.map(|avg| {
            IntegerRangeSampler::new(
                avg,
                branch.first_output_tokens_stdev,
                branch.first_output_tokens_min,
                branch.first_output_tokens_max,
                seed + 11 + b_idx as u64 * 2,
            )
        });

        for t in 0..branch.turns {
            let parents = if t == 0 {
                vec![ConversationParentRef {
                    parent_node_id: format!("main_{}", branch.at_turn),
                    history_context: HistoryContext::New,
                }]
            } else {
                vec![ConversationParentRef {
                    parent_node_id: format!("branch_{b_idx}_{}", t - 1),
                    history_context: HistoryContext::Full,
                }]
            };

            // Prefer branch-local first_* then inherit parent first_*.
            let prompt_tokens = if t == 0 {
                if let Some(s) = branch_first_prompt.as_mut() {
                    s.sample()
                } else if let Some(s) = parent_first_prompt.as_deref_mut() {
                    s.sample()
                } else {
                    prompt_sampler.sample()
                }
            } else {
                prompt_sampler.sample()
            };

            let output_tokens = if t == 0 {
                if let Some(s) = branch_first_output.as_mut() {
                    Some(s.sample())
                } else if let Some(s) = parent_first_output.as_deref_mut() {
                    Some(s.sample())
                } else {
                    output_sampler.as_mut().map(|s| s.sample())
                }
            } else {
                output_sampler.as_mut().map(|s| s.sample())
            };

            let unique = format!("{iteration} {samples_count} b{b_idx}_{t} ");
            let text = create_prompt(tokenizer, prompt_tokens as usize, &unique, filler)?;

            let mut columns = Map::new();
            columns.insert("text_column".into(), json!([text]));
            columns.insert("prompt_tokens_count_column".into(), json!([prompt_tokens]));
            if let Some(out) = output_tokens {
                columns.insert("output_tokens_count_column".into(), json!([out]));
            }

            turns.push(ConversationTurnData {
                node_id: format!("branch_{b_idx}_{t}"),
                agent_id: branch.agent_id.clone(),
                parents,
                columns,
                settings: None,
            });
        }
        Ok(())
    }
}

/// Parse `tools` (a JSON string or already-parsed value) into a tool
/// definition array, falling back to a placeholder schema when absent or empty.
pub(crate) fn resolve_tool_defs(tools: Option<&Value>) -> Vec<Value> {
    let Some(tools) = tools else {
        return guidellm_schemas::default_synthetic_tools();
    };
    let parsed = if let Some(text) = tools.as_str() {
        serde_json::from_str::<Value>(text).unwrap_or(Value::Null)
    } else {
        tools.clone()
    };
    parsed
        .as_array()
        .cloned()
        .filter(|items| !items.is_empty())
        .unwrap_or_else(guidellm_schemas::default_synthetic_tools)
}

/// Build a mock tool-result JSON string for a synthetic tool-response
/// injection turn, with filler text sized by `sampler` (or a tiny default).
pub(crate) fn tool_response_text(
    tokenizer: &dyn Tokenizer,
    sampler: Option<&mut IntegerRangeSampler>,
    filler: &mut dyn Filler,
) -> Result<String, DataError> {
    let Some(sampler) = sampler else {
        return Ok(DEFAULT_SYNTHETIC_TOOL_RESPONSE.to_string());
    };
    let tokens = sampler.sample() as usize;
    let body = create_prompt(tokenizer, tokens, "", filler)?;
    Ok(json!({"result": body}).to_string())
}

/// Tool responses on a trace share the copy's filler, including its RNG.
pub(crate) fn tool_response_from_builder(
    tokenizer: &dyn Tokenizer,
    sampler: Option<&mut IntegerRangeSampler>,
    builder: &HashPromptBuilder,
) -> Result<String, DataError> {
    let Some(sampler) = sampler else {
        return Ok(DEFAULT_SYNTHETIC_TOOL_RESPONSE.to_string());
    };
    let tokens = sampler.sample() as usize;
    let body = builder.fill_text(tokenizer, tokens)?;
    Ok(json!({"result": body}).to_string())
}

/// Exact-count prompt text. `unique` is the prefix synthetic graphs already build.
pub(crate) fn create_prompt(
    tokenizer: &dyn Tokenizer,
    prompt_tokens_count: usize,
    unique: &str,
    filler: &mut dyn Filler,
) -> Result<String, DataError> {
    if prompt_tokens_count == 0 {
        return Ok(String::new());
    }
    filler.text(tokenizer, prompt_tokens_count, unique)
}

/// Sample a required token count for `turn_index`: `first` (if present)
/// overrides `main` only for the very first turn (index 0).
fn sample_turn_tokens(
    turn_index: usize,
    main: &mut IntegerRangeSampler,
    first: &mut Option<IntegerRangeSampler>,
) -> Option<u64> {
    if turn_index == 0 {
        if let Some(s) = first.as_mut() {
            return Some(s.sample());
        }
    }
    Some(main.sample())
}

/// Same first-turn-override rule as [`sample_turn_tokens`], but for an
/// optional (output-token) sampler that may be entirely absent.
fn sample_turn_tokens_opt(
    turn_index: usize,
    main: Option<&mut IntegerRangeSampler>,
    first: Option<&mut IntegerRangeSampler>,
) -> Option<u64> {
    if turn_index == 0 {
        if let Some(s) = first {
            return Some(s.sample());
        }
    }
    main.map(|s| s.sample())
}

/// Columns are stored as single-element arrays (interchange format); read the
/// first element as a string, or fall back to a bare string value.
fn first_column_str(columns: &Map<String, Value>, key: &str) -> Option<String> {
    columns.get(key).and_then(|v| {
        v.as_array()
            .and_then(|a| a.first())
            .and_then(|x| x.as_str().map(|s| s.to_string()))
            .or_else(|| v.as_str().map(|s| s.to_string()))
    })
}

fn string_list(value: &Value) -> Vec<String> {
    match value {
        Value::Array(items) => items
            .iter()
            .filter_map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .or_else(|| Some(item.to_string()))
            })
            .collect(),
        Value::String(text) => vec![text.clone()],
        _ => Vec::new(),
    }
}

/// Same single-element-array convention as [`first_column_str`], for integers.
fn first_column_u64(columns: &Map<String, Value>, key: &str) -> Option<u64> {
    columns.get(key).and_then(|v| {
        v.as_array()
            .and_then(|a| a.first())
            .and_then(|x| x.as_u64())
            .or_else(|| v.as_u64())
    })
}

/// Convert interchange-level turn data (columns) into finalized
/// `(ConversationTurnData, GenerationRequest)` pairs ready for graph construction.
///
/// Consumes the generated turns so each one moves into the graph instead of
/// being cloned; output is preallocated to the turn count.
fn finalize_turns(
    turns: Vec<ConversationTurnData>,
) -> Result<Vec<(ConversationTurnData, GenerationRequest)>, DataError> {
    let mut out = Vec::with_capacity(turns.len());
    for turn in turns {
        let turn_type = match first_column_str(&turn.columns, "turn_type_column").as_deref() {
            Some("client_tool_call") => TurnType::ClientToolCall,
            Some("tool_response_injection") => TurnType::ToolResponseInjection,
            Some("server_tool_call") => TurnType::ServerToolCall,
            _ => TurnType::Standard,
        };
        let text = first_column_str(&turn.columns, "text_column").unwrap_or_default();
        if text.is_empty() && turn_type != TurnType::ToolResponseInjection {
            return Err(DataError::Message(format!(
                "turn {} missing text",
                turn.node_id
            )));
        }
        let prompt_tokens = first_column_u64(&turn.columns, "prompt_tokens_count_column")
            .unwrap_or_else(|| text.split_whitespace().count() as u64);
        let output_tokens = first_column_u64(&turn.columns, "output_tokens_count_column");
        let mut request = GenerationRequest::new(text, prompt_tokens, output_tokens);
        request.turn_type = turn_type;
        if turn_type == TurnType::ToolResponseInjection {
            request.text = None;
        }
        if let Some(prefix) = first_column_str(&turn.columns, "prefix_column") {
            request.prefix = Some(prefix);
        }
        if let Some(tools) = turn.columns.get("tools_column") {
            let tools = tools
                .as_array()
                .and_then(|items| items.first())
                .filter(|first| first.as_array().is_some())
                .unwrap_or(tools);
            request.tools = Some(resolve_tool_defs(Some(tools)));
        }
        request.tool_choice = first_column_str(&turn.columns, "tool_choice_column");
        if let Some(responses) = turn.columns.get("tool_response_column") {
            request.tool_responses = string_list(responses);
        }
        out.push((turn, request));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use guidellm_config::BranchSpec;

    #[test]
    fn branch_validation() {
        let cfg = SyntheticTextDataArgs {
            prompt_tokens: 8,
            prompt_tokens_stdev: None,
            prompt_tokens_min: None,
            prompt_tokens_max: None,
            output_tokens: Some(4),
            output_tokens_stdev: None,
            output_tokens_min: None,
            output_tokens_max: None,
            first_prompt_tokens: None,
            first_prompt_tokens_stdev: None,
            first_prompt_tokens_min: None,
            first_prompt_tokens_max: None,
            first_output_tokens: None,
            first_output_tokens_stdev: None,
            first_output_tokens_min: None,
            first_output_tokens_max: None,
            delay: None,
            delay_stdev: None,
            delay_min: None,
            delay_max: None,
            turns: 10,
            branches: vec![BranchSpec {
                at_turn: 3,
                turns: 4,
                merge_after: 3,
                agent_id: "worker".into(),
                first_prompt_tokens: None,
                first_prompt_tokens_stdev: None,
                first_prompt_tokens_min: None,
                first_prompt_tokens_max: None,
                first_output_tokens: None,
                first_output_tokens_stdev: None,
                first_output_tokens_min: None,
                first_output_tokens_max: None,
            }],
            tool_call_turns: vec![],
            server_tool_call_turns: vec![],
            tools: None,
            tool_response_tokens: None,
            tool_response_tokens_stdev: None,
            tool_response_tokens_min: None,
            tool_response_tokens_max: None,
            filler: guidellm_config::FillerKind::Zipf,
            filler_path: None,
        };
        assert!(cfg.validate().is_ok());
        // merge at 3+3=6 < 10
        let mut bad = cfg.clone();
        bad.branches[0].merge_after = 8;
        assert!(bad.validate().is_err());
    }
}
