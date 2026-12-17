//! DAG history assembly for branched conversations.

use guidellm_scheduler::DAGExecutionState;
use guidellm_schemas::{
    ConversationEdge, ConversationGraph, ConversationNode, GenerationRequest, GenerationResponse,
    HistoryContext, RequestSettings, ToolCall, ToolCallFunction, ToolResultMessage, TurnType,
};
use indexmap::IndexMap;

fn node(id: &str, text: &str) -> ConversationNode {
    ConversationNode {
        node_id: id.into(),
        agent_id: "default".into(),
        request: GenerationRequest::new(text, 1, Some(1)),
        settings: RequestSettings::default(),
    }
}

/// Branch merge uses last-edge semantics from the branch tip.
///
/// ## WRITTEN BY AI ##
#[test]
fn assemble_history_branch_merge() {
    let mut nodes = IndexMap::new();
    nodes.insert("main_0".into(), node("main_0", "m0"));
    nodes.insert("main_1".into(), node("main_1", "m1"));
    nodes.insert("branch_0_0".into(), node("branch_0_0", "b0"));
    nodes.insert("main_2".into(), node("main_2", "m2"));

    let edges = vec![
        ConversationEdge {
            source_node_id: "main_0".into(),
            target_node_id: "main_1".into(),
            history_context: HistoryContext::Full,
        },
        ConversationEdge {
            source_node_id: "main_1".into(),
            target_node_id: "branch_0_0".into(),
            history_context: HistoryContext::New,
        },
        ConversationEdge {
            source_node_id: "main_1".into(),
            target_node_id: "main_2".into(),
            history_context: HistoryContext::Full,
        },
        ConversationEdge {
            source_node_id: "branch_0_0".into(),
            target_node_id: "main_2".into(),
            history_context: HistoryContext::Last,
        },
    ];
    let graph = ConversationGraph {
        graph_id: "g".into(),
        nodes,
        edges,
        request_infos: IndexMap::new(),
    };
    graph.validate().unwrap();

    let mut state = DAGExecutionState::new(graph).expect("valid graph");
    // branch with new context should see empty history
    state.claim_node("main_0").unwrap();
    state.mark_completed(
        "main_0",
        &GenerationRequest::new("m0", 1, Some(1)),
        Some(&GenerationResponse {
            text: Some("a0".into()),
            ..Default::default()
        }),
    );
    state.claim_node("main_1").unwrap();
    state.mark_completed(
        "main_1",
        &GenerationRequest::new("m1", 1, Some(1)),
        Some(&GenerationResponse {
            text: Some("a1".into()),
            ..Default::default()
        }),
    );
    state.claim_node("branch_0_0").unwrap();
    let branch_hist = state.assemble_history("branch_0_0");
    assert!(branch_hist.is_empty(), "new edge should clear history");

    state.mark_completed(
        "branch_0_0",
        &GenerationRequest::new("b0", 1, Some(1)),
        Some(&GenerationResponse {
            text: Some("ba".into()),
            ..Default::default()
        }),
    );

    let merge_hist = state.assemble_history("main_2");
    let roles: Vec<_> = merge_hist.iter().map(|m| m.role.as_str()).collect();
    let contents: Vec<_> = merge_hist.iter().map(|m| m.content.as_str()).collect();
    // Full walk of main_1 ancestors + last pair from branch.
    assert!(contents.contains(&"m0"));
    assert!(contents.contains(&"m1"));
    assert!(contents.contains(&"b0"));
    assert!(contents.contains(&"ba"));
    assert!(roles.contains(&"user"));
    assert!(roles.contains(&"assistant"));
}

fn two_turn_graph() -> ConversationGraph {
    let mut nodes = IndexMap::new();
    nodes.insert("main_0".into(), node("main_0", "m0"));
    nodes.insert("main_1".into(), node("main_1", "m1"));
    let graph = ConversationGraph {
        graph_id: "g".into(),
        nodes,
        edges: vec![ConversationEdge {
            source_node_id: "main_0".into(),
            target_node_id: "main_1".into(),
            history_context: HistoryContext::Full,
        }],
        request_infos: IndexMap::new(),
    };
    graph.validate().unwrap();
    graph
}

/// Prior reasoning is wrapped according to `multiturn_reasoning`.
///
/// ## WRITTEN BY AI ##
#[test]
fn multiturn_reasoning_wraps_prior_assistant_content() {
    use guidellm_config::MultiturnReasoning;

    let mut state = DAGExecutionState::new(two_turn_graph()).expect("valid graph");
    state.claim_node("main_0").unwrap();
    state.mark_completed(
        "main_0",
        &GenerationRequest::new("m0", 1, Some(1)),
        Some(&GenerationResponse {
            text: Some("answer".into()),
            reasoning_text: Some("why".into()),
            ..Default::default()
        }),
    );

    let disabled = state.assemble_history("main_1");
    let assistant = disabled
        .iter()
        .find(|message| message.role == "assistant")
        .unwrap();
    assert_eq!(assistant.content, "answer");

    let enabled = state.assemble_history_with("main_1", &MultiturnReasoning::Bool(true));
    let assistant = enabled
        .iter()
        .find(|message| message.role == "assistant")
        .unwrap();
    assert_eq!(assistant.content, " thinkingwhy</think>answer");

    let custom = state.assemble_history_with(
        "main_1",
        &MultiturnReasoning::Template("<r>{reasoning}</r>".into()),
    );
    let assistant = custom
        .iter()
        .find(|message| message.role == "assistant")
        .unwrap();
    assert_eq!(assistant.content, "<r>why</r>answer");
}

/// A reasoning-only prior turn is replayed when wrapping is enabled.
///
/// ## WRITTEN BY AI ##
#[test]
fn multiturn_reasoning_replays_reasoning_only_turn() {
    use guidellm_config::MultiturnReasoning;

    let mut state = DAGExecutionState::new(two_turn_graph()).expect("valid graph");
    state.claim_node("main_0").unwrap();
    state.mark_completed(
        "main_0",
        &GenerationRequest::new("m0", 1, Some(1)),
        Some(&GenerationResponse {
            reasoning_text: Some("why".into()),
            ..Default::default()
        }),
    );

    let disabled = state.assemble_history("main_1");
    assert!(!disabled.iter().any(|message| message.role == "assistant"));

    let enabled = state.assemble_history_with("main_1", &MultiturnReasoning::Bool(true));
    let assistant = enabled
        .iter()
        .find(|message| message.role == "assistant")
        .unwrap();
    assert_eq!(assistant.content, " thinkingwhy</think>");
}

fn tool_call(id: &str, city: &str) -> ToolCall {
    ToolCall {
        id: id.into(),
        type_: "function".into(),
        function: ToolCallFunction {
            name: "get_weather".into(),
            arguments: format!(r#"{{"city": "{city}"}}"#),
        },
    }
}

/// A multi-step tool loop replays follow-up tool calls returned by an
/// injection turn, without orphaning the next tool result.
///
/// ## WRITTEN BY AI ##
#[test]
fn injection_turn_follow_up_tool_calls_in_history() {
    use guidellm_config::MultiturnReasoning;

    let mut first = GenerationRequest::new("Weather in Paris and London?", 4, None);
    first.turn_type = TurnType::ClientToolCall;
    let mut injection = GenerationRequest::new("", 0, None);
    injection.turn_type = TurnType::ToolResponseInjection;
    injection.text = None;
    let mut final_injection = GenerationRequest::new("", 0, None);
    final_injection.turn_type = TurnType::ToolResponseInjection;
    final_injection.text = None;

    let mut nodes = IndexMap::new();
    nodes.insert(
        "main_0".into(),
        ConversationNode {
            node_id: "main_0".into(),
            agent_id: "default".into(),
            request: first.clone(),
            settings: RequestSettings::default(),
        },
    );
    nodes.insert(
        "main_0_tool".into(),
        ConversationNode {
            node_id: "main_0_tool".into(),
            agent_id: "default".into(),
            request: injection.clone(),
            settings: RequestSettings::default(),
        },
    );
    nodes.insert(
        "main_0_tool_2".into(),
        ConversationNode {
            node_id: "main_0_tool_2".into(),
            agent_id: "default".into(),
            request: final_injection,
            settings: RequestSettings::default(),
        },
    );
    let graph = ConversationGraph {
        graph_id: "g".into(),
        nodes,
        edges: vec![
            ConversationEdge {
                source_node_id: "main_0".into(),
                target_node_id: "main_0_tool".into(),
                history_context: HistoryContext::Full,
            },
            ConversationEdge {
                source_node_id: "main_0_tool".into(),
                target_node_id: "main_0_tool_2".into(),
                history_context: HistoryContext::Full,
            },
        ],
        request_infos: IndexMap::new(),
    };
    graph.validate().unwrap();

    let mut state = DAGExecutionState::new(graph).expect("valid graph");
    state.claim_node("main_0").unwrap();
    state.mark_completed(
        "main_0",
        &first,
        Some(&GenerationResponse {
            tool_calls: Some(vec![tool_call("call_1", "Paris")]),
            ..Default::default()
        }),
    );
    state.claim_node("main_0_tool").unwrap();
    state.mark_completed(
        "main_0_tool",
        &injection,
        Some(&GenerationResponse {
            text: Some("Checking London.".into()),
            reasoning_text: Some("Need London too.".into()),
            tool_calls: Some(vec![tool_call("call_2", "London")]),
            injected_tool_messages: vec![ToolResultMessage {
                tool_call_id: "call_1".into(),
                content: "rainy, 57F".into(),
            }],
            ..Default::default()
        }),
    );

    let history = state.assemble_history("main_0_tool_2");
    let roles: Vec<_> = history
        .iter()
        .map(|message| message.role.as_str())
        .collect();
    assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
    assert_eq!(history[0].content, "Weather in Paris and London?");
    assert_eq!(history[1].tool_calls.as_ref().unwrap()[0].id, "call_1");
    assert_eq!(history[1].turn_type, TurnType::ClientToolCall);
    assert_eq!(history[2].tool_call_id.as_deref(), Some("call_1"));
    assert_eq!(history[2].content, "rainy, 57F");
    assert_eq!(history[3].content, "Checking London.");
    assert_eq!(history[3].tool_calls.as_ref().unwrap()[0].id, "call_2");
    assert_eq!(history[3].turn_type, TurnType::ToolResponseInjection);

    let with_reasoning =
        state.assemble_history_with("main_0_tool_2", &MultiturnReasoning::Bool(true));
    assert_eq!(
        with_reasoning[3].content,
        " thinkingNeed London too.</think>Checking London."
    );
    assert_eq!(
        with_reasoning[3].tool_calls.as_ref().unwrap()[0].id,
        "call_2"
    );
}
