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
