//! Branched synthetic graphs and exact token counts without the hub.

use std::sync::Arc;

use guidellm_config::{BranchSpec, SyntheticTextDataArgs};
use guidellm_data::SyntheticTextGenerator;
use guidellm_schemas::HistoryContext;
use guidellm_tokenizer::{Tokenizer, TokenizerError};

struct WordTokenizer;

impl Tokenizer for WordTokenizer {
    fn model(&self) -> &str {
        "words"
    }
    fn encode_len(&self, text: &str) -> Result<usize, TokenizerError> {
        Ok(text.split_whitespace().count())
    }
    fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        Ok((0..self.encode_len(text)? as u32).collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        Ok(ids
            .iter()
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" "))
    }
    fn trim_to_token_count(
        &self,
        text: &str,
        target_tokens: usize,
    ) -> Result<String, TokenizerError> {
        if target_tokens == 0 {
            return Ok(String::new());
        }
        let words: Vec<_> = text.split_whitespace().take(target_tokens).collect();
        if words.len() < target_tokens {
            return Err(TokenizerError::Tokenizer("short".into()));
        }
        Ok(words.join(" "))
    }
    fn make_text_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<String, TokenizerError> {
        let mut text = format!("{unique}{fill}");
        while self.encode_len(&text)? < target_tokens {
            text.push(' ');
            text.push_str(fill);
        }
        self.trim_to_token_count(&text, target_tokens)
    }
}

fn cfg() -> SyntheticTextDataArgs {
    SyntheticTextDataArgs {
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
    }
}

/// AGENTS branch example: fork is New, merge is Last, prompts match token counts.
///
/// ## WRITTEN BY AI ##
#[test]
fn branched_topology_and_token_counts() {
    let mut gen = SyntheticTextGenerator::new(cfg(), Arc::new(WordTokenizer), 1).unwrap();
    let graph = gen.next_graph().unwrap();
    assert!(graph.nodes.contains_key("main_0"));
    assert!(graph.nodes.contains_key("main_9"));
    assert!(graph.nodes.contains_key("branch_0_0"));
    assert!(graph.nodes.contains_key("branch_0_3"));
    let fork = graph
        .edges
        .iter()
        .find(|e| e.target_node_id == "branch_0_0")
        .unwrap();
    assert_eq!(fork.history_context, HistoryContext::New);
    assert_eq!(fork.source_node_id, "main_3");
    let merge = graph
        .edges
        .iter()
        .find(|e| e.source_node_id == "branch_0_3")
        .unwrap();
    assert_eq!(merge.history_context, HistoryContext::Last);
    assert_eq!(merge.target_node_id, "main_6");

    let tok = WordTokenizer;
    for node in graph.nodes.values() {
        let text = node.request.text.as_deref().unwrap();
        let expected = node.request.input_metrics.text_tokens.unwrap() as usize;
        assert_eq!(tok.encode_len(text).unwrap(), expected);
    }
}

/// Client tool turns grow the graph by an injection node and move the output budget.
///
/// ## WRITTEN BY AI ##
#[test]
fn synthetic_tool_call_turns_expand() {
    let mut args = cfg();
    args.turns = 2;
    args.branches.clear();
    args.tool_call_turns = vec![0];
    args.output_tokens = Some(4);
    let mut gen = SyntheticTextGenerator::new(args, Arc::new(WordTokenizer), 1).unwrap();
    let graph = gen.next_graph().unwrap();
    let call = &graph.nodes["main_0"].request;
    assert_eq!(call.turn_type, guidellm_schemas::TurnType::ClientToolCall);
    assert_eq!(
        call.tools.as_ref().unwrap()[0]["function"]["name"],
        "get_data"
    );
    assert!(call.output_metrics.text_tokens.is_none());
    let injection = &graph.nodes["main_0_tool"].request;
    assert_eq!(
        injection.turn_type,
        guidellm_schemas::TurnType::ToolResponseInjection
    );
    assert_eq!(
        injection.tool_responses,
        vec!["{\"status\": \"ok\"}".to_string()]
    );
    assert_eq!(injection.output_metrics.text_tokens, Some(4));
    assert!(injection.text.is_none());
    let follow = graph
        .edges
        .iter()
        .find(|edge| edge.target_node_id == "main_1")
        .unwrap();
    assert_eq!(follow.source_node_id, "main_0_tool");
}

/// A sampled tool response is JSON wrapped around generated text.
///
/// ## WRITTEN BY AI ##
#[test]
fn synthetic_custom_tools_and_response_wrapper() {
    let mut args = cfg();
    args.turns = 1;
    args.branches.clear();
    args.tool_call_turns = guidellm_config::coerce_tool_turns(serde_json::json!(1)).unwrap();
    args.tools = Some(serde_json::json!([{
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object"}}
    }]));
    args.tool_response_tokens = Some(3);
    let mut gen = SyntheticTextGenerator::new(args, Arc::new(WordTokenizer), 7).unwrap();
    let graph = gen.next_graph().unwrap();
    let call = &graph.nodes["main_0"].request;
    assert_eq!(
        call.tools.as_ref().unwrap()[0]["function"]["name"],
        "lookup"
    );
    let injection = &graph.nodes["main_0_tool"].request;
    let parsed: serde_json::Value = serde_json::from_str(&injection.tool_responses[0]).unwrap();
    assert!(parsed.get("result").and_then(|v| v.as_str()).is_some());
}

/// Overlapping client and server tool turns are rejected.
///
/// ## WRITTEN BY AI ##
#[test]
fn synthetic_tool_turn_overlap_is_rejected() {
    let mut args = cfg();
    args.turns = 2;
    args.tool_call_turns = vec![0];
    args.server_tool_call_turns = vec![0];
    assert!(args.validate().is_err());
}
