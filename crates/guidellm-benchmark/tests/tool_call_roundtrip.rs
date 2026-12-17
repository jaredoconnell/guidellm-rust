//! Synthetic tool turns against the mock server.

use std::sync::Arc;

use guidellm_backend::{Backend, HistoryMessage, OpenaiHttpBackend};
use guidellm_config::{OpenaiHttpBackendArgs, SyntheticTextDataArgs};
use guidellm_data::SyntheticTextGenerator;
use guidellm_mock_server::{serve_listener, MockServerConfig};
use guidellm_scheduler::DAGExecutionState;
use guidellm_schemas::{RequestInfo, TurnType};
use guidellm_tokenizer::{Tokenizer, TokenizerError};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

struct WordTokenizer;

impl Tokenizer for WordTokenizer {
    fn model(&self) -> &str {
        "words"
    }
    fn encode_len(&self, text: &str) -> Result<usize, TokenizerError> {
        Ok(text.split_whitespace().count().max(1))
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
        let words: Vec<_> = text.split_whitespace().take(target_tokens.max(1)).collect();
        Ok(words.join(" "))
    }
    fn make_text_with_token_count(
        &self,
        target_tokens: usize,
        unique: &str,
        fill: &str,
    ) -> Result<String, TokenizerError> {
        let mut text = format!("{unique}{fill}");
        while self.encode_len(&text)? < target_tokens.max(1) {
            text.push(' ');
            text.push_str(fill);
        }
        self.trim_to_token_count(&text, target_tokens.max(1))
    }
}

fn synthetic_args() -> SyntheticTextDataArgs {
    serde_json::from_value(serde_json::json!({
        "prompt_tokens": 4,
        "output_tokens": 2,
        "turns": 1,
        "tool_call_turns": 1
    }))
    .unwrap()
}

/// A synthetic tool turn receives a mock tool call and the injection sends that id.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn synthetic_tool_call_round_trip() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let config = MockServerConfig {
        ttft_ms: 0.0,
        ttft_ms_std: 0.0,
        itl_ms: 0.0,
        itl_ms_std: 0.0,
        output_tokens: 4,
        output_tokens_std: 0.0,
        ..MockServerConfig::default()
    };
    tokio::spawn(async move {
        serve_listener(config, listener).await.unwrap();
    });

    let mut generator =
        SyntheticTextGenerator::new(synthetic_args(), Arc::new(WordTokenizer), 1).unwrap();
    let graph = generator.next_graph().unwrap();
    let call = graph.nodes.get("main_0").unwrap().request.clone();
    assert_eq!(call.turn_type, TurnType::ClientToolCall);

    let mut backend = OpenaiHttpBackend::new(OpenaiHttpBackendArgs {
        target: format!("http://{addr}"),
        model: "mock".into(),
        validate_backend: false,
        stream: true,
        ..OpenaiHttpBackendArgs::default()
    });
    backend.process_startup().await.unwrap();
    let cancel = CancellationToken::new();
    let first = backend
        .resolve(&call, RequestInfo::default(), &[], cancel.clone())
        .await
        .unwrap();
    let live_id = first.response.tool_calls.as_ref().unwrap()[0].id.clone();
    assert_eq!(live_id, "call_mock");

    let mut state = DAGExecutionState::new(graph.clone()).expect("valid graph");
    state.claim_node("main_0").unwrap();
    state.mark_completed("main_0", &call, Some(&first.response));
    let history: Vec<HistoryMessage> = state.assemble_history("main_0_tool");
    let injection = graph.nodes.get("main_0_tool").unwrap().request.clone();
    let second = backend
        .resolve(&injection, RequestInfo::default(), &history, cancel)
        .await
        .unwrap();
    let args: serde_json::Value =
        serde_json::from_str(second.request_args.unwrap().as_str()).unwrap();
    let messages = args["body"]["messages"].as_array().unwrap();
    let tool = messages
        .iter()
        .find(|message| message["role"] == "tool")
        .unwrap();
    assert_eq!(tool["tool_call_id"], live_id);
    assert_eq!(tool["content"], "{\"status\": \"ok\"}");
}
