//! DAG history assembly for branched conversations.

use guidellm_scheduler::DAGExecutionState;
use guidellm_schemas::{
    ConversationEdge, ConversationGraph, ConversationNode, GenerationRequest, GenerationResponse,
    HistoryContext, RequestSettings,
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

    let mut state = DAGExecutionState::new(graph);
    // branch with new context should see empty history
    state.claim_node("main_0").unwrap();
    state.mark_completed(
        "main_0",
        GenerationRequest::new("m0", 1, Some(1)),
        Some(GenerationResponse {
            text: Some("a0".into()),
            ..Default::default()
        }),
    );
    state.claim_node("main_1").unwrap();
    state.mark_completed(
        "main_1",
        GenerationRequest::new("m1", 1, Some(1)),
        Some(GenerationResponse {
            text: Some("a1".into()),
            ..Default::default()
        }),
    );
    state.claim_node("branch_0_0").unwrap();
    let branch_hist = state.assemble_history("branch_0_0");
    assert!(branch_hist.is_empty(), "new edge should clear history");

    state.mark_completed(
        "branch_0_0",
        GenerationRequest::new("b0", 1, Some(1)),
        Some(GenerationResponse {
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

    let mut state = DAGExecutionState::new(two_turn_graph());
    state.claim_node("main_0").unwrap();
    state.mark_completed(
        "main_0",
        GenerationRequest::new("m0", 1, Some(1)),
        Some(GenerationResponse {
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

    let mut state = DAGExecutionState::new(two_turn_graph());
    state.claim_node("main_0").unwrap();
    state.mark_completed(
        "main_0",
        GenerationRequest::new("m0", 1, Some(1)),
        Some(GenerationResponse {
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
