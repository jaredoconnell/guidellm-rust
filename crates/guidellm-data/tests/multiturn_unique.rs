//! Multiturn synthetic prompts must differ across turns.

use std::sync::Arc;

use guidellm_config::SyntheticTextDataArgs;
use guidellm_data::SyntheticTextGenerator;
use guidellm_tokenizer::HfTokenizer;

/// Consecutive turns in one conversation get distinct prompt text.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn multiturn_prompts_are_not_identical() {
    let model = std::env::var("GUIDELLM_TEST_TOKENIZER")
        .unwrap_or_else(|_| "hf-internal-testing/llama-tokenizer".into());
    let tokenizer = match HfTokenizer::from_pretrained(&model).await {
        Ok(t) => t,
        Err(e) => {
            eprintln!("skipping multiturn uniqueness test; tokenizer load failed: {e}");
            return;
        }
    };

    let cfg = SyntheticTextDataArgs {
        prompt_tokens: 16,
        prompt_tokens_stdev: None,
        prompt_tokens_min: None,
        prompt_tokens_max: None,
        output_tokens: Some(8),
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
        turns: 5,
        branches: vec![],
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

    let mut gen = SyntheticTextGenerator::new(cfg, Arc::new(tokenizer), 42).unwrap();
    let graph = gen.next_graph().unwrap();
    let texts: Vec<String> = graph
        .nodes
        .values()
        .map(|n| n.request.text.clone().unwrap_or_default())
        .collect();

    assert_eq!(texts.len(), 5);
    for (i, a) in texts.iter().enumerate() {
        for (j, b) in texts.iter().enumerate() {
            if i != j {
                assert_ne!(
                    a, b,
                    "turns {i} and {j} produced identical synthetic text:\n{a}"
                );
            }
        }
    }
}
