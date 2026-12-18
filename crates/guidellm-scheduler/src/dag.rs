//! DAG execution state and history assembly (port of Python scheduler/dag.py).

use std::collections::{HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};

use guidellm_backend::HistoryMessage;
use guidellm_config::MultiturnReasoning;
use guidellm_schemas::{
    ConversationEdge, ConversationGraph, GenerationRequest, GenerationResponse, GraphError,
    HistoryContext, ToolCall, ToolResultMessage, TurnType,
};

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// The subset of a completed response that chat history needs.
#[derive(Clone)]
struct CompletedResponse {
    injected_tool_messages: Vec<ToolResultMessage>,
    reasoning_text: Option<String>,
    text: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
    response_id: Option<String>,
}

/// History-specific view of one completed node.
///
/// Only the fields `append_pair` replays are retained, so the scheduler can
/// move the full request/response into the metrics channel.
#[derive(Clone)]
pub struct CompletedNodeData {
    /// User-side messages replayed for this turn (recorded transcript or text).
    user_messages: Vec<HistoryMessage>,
    turn_type: TurnType,
    response: Option<CompletedResponse>,
}

impl CompletedNodeData {
    fn from_parts(request: &GenerationRequest, response: Option<&GenerationResponse>) -> Self {
        let user_messages = if let Some(recorded) = &request.messages {
            recorded
                .iter()
                .filter_map(guidellm_backend::history_from_recorded)
                .collect()
        } else if let Some(text) = &request.text {
            vec![HistoryMessage {
                role: "user".into(),
                content: text.clone(),
                ..Default::default()
            }]
        } else {
            Vec::new()
        };
        Self {
            user_messages,
            turn_type: request.turn_type,
            response: response.map(|response| CompletedResponse {
                injected_tool_messages: response.injected_tool_messages.clone(),
                reasoning_text: response.reasoning_text.clone(),
                text: response.text.clone(),
                tool_calls: response.tool_calls.clone(),
                response_id: response.response_id.clone(),
            }),
        }
    }
}

/// Tracks which conversation-graph nodes are ready, in flight, or completed,
/// so the scheduler can dispatch nodes as their parents finish and their
/// dataset `requeue_delay` (think time) elapses.
pub struct DAGExecutionState {
    graph: ConversationGraph,
    incoming: HashMap<String, Vec<ConversationEdge>>,
    outgoing: HashMap<String, Vec<ConversationEdge>>,
    remaining_parents: HashMap<String, usize>,
    available_after: HashMap<String, f64>,
    completed: HashMap<String, CompletedNodeData>,
    in_progress: HashSet<String>,
    aborted: bool,
    apply_requeue_delay: bool,
    /// Path-depth turn index per node, computed once at construction.
    turn_depths: HashMap<String, u64>,
}

impl DAGExecutionState {
    /// Build a state that applies dataset `requeue_delay` between turns.
    pub fn new(graph: ConversationGraph) -> Result<Self, GraphError> {
        Self::with_requeue_delay(graph, true)
    }

    /// Build a state that either applies or ignores dataset `requeue_delay`.
    ///
    /// Strategies that compute their own between-turn timing, such as trace
    /// replay, pass `false`. The graph is validated here so callers cannot
    /// inject dangling edges or cycles into the executor.
    pub fn with_requeue_delay(
        graph: ConversationGraph,
        apply_requeue_delay: bool,
    ) -> Result<Self, GraphError> {
        graph.validate()?;
        let mut incoming: HashMap<String, Vec<ConversationEdge>> = HashMap::new();
        let mut outgoing: HashMap<String, Vec<ConversationEdge>> = HashMap::new();
        let mut parent_count: HashMap<String, usize> = HashMap::new();
        for key in graph.nodes.keys() {
            incoming.insert(key.clone(), Vec::new());
            outgoing.insert(key.clone(), Vec::new());
            parent_count.insert(key.clone(), 0usize);
        }

        for edge in &graph.edges {
            incoming
                .entry(edge.target_node_id.clone())
                .or_default()
                .push(edge.clone());
            outgoing
                .entry(edge.source_node_id.clone())
                .or_default()
                .push(edge.clone());
            *parent_count.entry(edge.target_node_id.clone()).or_default() += 1;
        }

        // Turn depth is a pure function of the validated acyclic graph, so
        // compute it once in topological order instead of walking parents per
        // request. A new edge contributes nothing, last adds one, and full
        // adds the parent's depth plus one, taking the maximum with zero.
        let mut turn_depths: HashMap<String, u64> = HashMap::with_capacity(graph.nodes.len());
        for node_id in graph.topological_order() {
            let mut depth = 0u64;
            for edge in incoming.get(&node_id).into_iter().flatten() {
                match edge.history_context {
                    HistoryContext::New => {}
                    HistoryContext::Last => depth = depth.max(1),
                    HistoryContext::Full => {
                        let parent = turn_depths.get(&edge.source_node_id).copied().unwrap_or(0);
                        depth = depth.max(parent + 1);
                    }
                }
            }
            turn_depths.insert(node_id, depth);
        }

        let available_after = graph.nodes.keys().map(|k| (k.clone(), 0.0)).collect();
        Ok(Self {
            remaining_parents: parent_count,
            graph,
            incoming,
            outgoing,
            available_after,
            completed: HashMap::new(),
            in_progress: HashSet::new(),
            aborted: false,
            apply_requeue_delay,
            turn_depths,
        })
    }

    pub fn graph(&self) -> &ConversationGraph {
        &self.graph
    }

    pub fn is_complete(&self) -> bool {
        self.completed.len() == self.graph.nodes.len()
    }

    pub fn is_aborted(&self) -> bool {
        self.aborted
    }

    pub fn abort(&mut self) {
        self.aborted = true;
    }

    /// Find a node with no pending parents: an already-ready one if any, else
    /// the one with the earliest future `available_after` (for callers that
    /// want to wait rather than poll).
    pub fn next_node_ready_at(&self) -> Option<(String, f64)> {
        if self.aborted {
            return None;
        }
        let now = now();
        let mut earliest_delayed: Option<(String, f64)> = None;
        for nid in self.graph.nodes.keys() {
            if self.completed.contains_key(nid) || self.in_progress.contains(nid) {
                continue;
            }
            if self.remaining_parents.get(nid).copied().unwrap_or(0) != 0 {
                continue;
            }
            let Some(&ready_at) = self.available_after.get(nid) else {
                continue;
            };
            if now >= ready_at {
                return Some((nid.clone(), ready_at));
            }
            if earliest_delayed
                .as_ref()
                .map(|(_, t)| ready_at < *t)
                .unwrap_or(true)
            {
                earliest_delayed = Some((nid.clone(), ready_at));
            }
        }
        earliest_delayed
    }

    /// Mark `node_id` as in-progress, failing if it's already claimed/done,
    /// still has unmet parents, or its `requeue_delay` hasn't elapsed yet.
    pub fn claim_node(&mut self, node_id: &str) -> Result<(), String> {
        if !self.graph.nodes.contains_key(node_id) {
            return Err(format!("Node '{node_id}' not in graph"));
        }
        if self.completed.contains_key(node_id) || self.in_progress.contains(node_id) {
            return Err(format!("Node '{node_id}' is not claimable"));
        }
        if self.remaining_parents.get(node_id).copied().unwrap_or(0) != 0 {
            return Err(format!("Node '{node_id}' still has unmet parents"));
        }
        if now() < self.available_after.get(node_id).copied().unwrap_or(0.0) {
            return Err(format!("Node '{node_id}' is still time-gated"));
        }
        self.in_progress.insert(node_id.to_string());
        Ok(())
    }

    /// Record a node's result, decrement its children's pending-parent counts,
    /// and return the children that just became fully unblocked. When requeue
    /// gating is enabled, their `available_after` is pushed out by this node's
    /// `requeue_delay`.
    pub fn mark_completed(
        &mut self,
        node_id: &str,
        request: &GenerationRequest,
        response: Option<&GenerationResponse>,
    ) -> Vec<String> {
        self.completed.insert(
            node_id.to_string(),
            CompletedNodeData::from_parts(request, response),
        );
        self.in_progress.remove(node_id);

        let completed_at = now();
        let requeue_delay = if self.apply_requeue_delay {
            self.graph
                .nodes
                .get(node_id)
                .and_then(|n| n.settings.requeue_delay)
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let unlock_at = completed_at + requeue_delay;

        let mut newly_ready = Vec::new();
        // Borrow the outgoing edge list directly: it's a different field from
        // `remaining_parents`/`available_after`/`graph`, so no clone is needed.
        for edge in self.outgoing.get(node_id).into_iter().flatten() {
            let child = &edge.target_node_id;
            let Some(rem) = self.remaining_parents.get_mut(child) else {
                continue;
            };
            *rem = rem.saturating_sub(1);
            if *rem == 0 && !self.completed.contains_key(child) {
                if let Some(info) = self.graph.request_infos.get_mut(child) {
                    // Think time stays on available_after and is not predecessor delay.
                    info.timings.predecessor_completed = Some(completed_at);
                }
                if let Some(entry) = self.available_after.get_mut(child) {
                    *entry = (*entry).max(unlock_at);
                }
                newly_ready.push(child.clone());
            }
        }
        newly_ready
    }

    /// Assemble chat history for a node using edge history_context semantics.
    /// Path-depth turn index matching Python `DAGExecutionState.compute_turn_index`.
    pub fn compute_turn_index(&self, node_id: &str) -> u64 {
        self.turn_depths.get(node_id).copied().unwrap_or(0)
    }

    /// Build the chat history to send with `node_id`'s request, by walking
    /// its incoming edges and replaying completed parent turns according to
    /// each edge's [`HistoryContext`] (none/last-turn-only/full-ancestry).
    pub fn assemble_history(&self, node_id: &str) -> Vec<HistoryMessage> {
        self.assemble_history_with(node_id, &MultiturnReasoning::default())
    }

    /// Same as [`Self::assemble_history`], formatting prior reasoning text
    /// according to `reasoning_mode`.
    pub fn assemble_history_with(
        &self,
        node_id: &str,
        reasoning_mode: &MultiturnReasoning,
    ) -> Vec<HistoryMessage> {
        let mut messages = Vec::new();

        for edge in self.incoming.get(node_id).into_iter().flatten() {
            match edge.history_context {
                HistoryContext::New => {
                    // Fresh context — no history from this parent.
                }
                HistoryContext::Last => {
                    if let Some(data) = self.completed.get(&edge.source_node_id) {
                        append_pair(&mut messages, data, reasoning_mode);
                    }
                }
                HistoryContext::Full => {
                    // Replay in topological order among `edge.source_node_id`'s
                    // full-walked ancestors.
                    let ordered = topological_ancestors(self, &edge.source_node_id);
                    for nid in ordered {
                        if let Some(data) = self.completed.get(&nid) {
                            append_pair(&mut messages, data, reasoning_mode);
                        }
                    }
                    // Also append last-boundary parents of nodes on the path that aren't full-walked.
                    for parent_edge in self
                        .incoming
                        .get(&edge.source_node_id)
                        .into_iter()
                        .flatten()
                    {
                        if parent_edge.history_context == HistoryContext::Last {
                            if let Some(data) = self.completed.get(&parent_edge.source_node_id) {
                                append_pair(&mut messages, data, reasoning_mode);
                            }
                        }
                    }
                }
            }
        }
        messages
    }
}

/// Append one completed node's user turn, injected tool results, and
/// assistant turn (in that order) onto a growing history list.
fn append_pair(
    messages: &mut Vec<HistoryMessage>,
    data: &CompletedNodeData,
    reasoning_mode: &MultiturnReasoning,
) {
    // Recorded transcripts already include the user side; `from_parts` builds
    // exactly one user-side representation, so extending cannot duplicate it.
    messages.extend(data.user_messages.iter().cloned());
    if let Some(resp) = &data.response {
        for injected in &resp.injected_tool_messages {
            messages.push(HistoryMessage {
                role: "tool".into(),
                content: injected.content.clone(),
                tool_call_id: Some(injected.tool_call_id.clone()),
                ..Default::default()
            });
        }
        let wrapped = reasoning_mode.wrap(resp.reasoning_text.as_deref());
        if resp.text.is_some()
            || resp.tool_calls.is_some()
            || resp.response_id.is_some()
            || wrapped.is_some()
        {
            let text = resp.text.clone().unwrap_or_default();
            let content = match wrapped {
                Some(reasoning) => format!("{reasoning}{text}"),
                None => text,
            };
            messages.push(HistoryMessage {
                role: "assistant".into(),
                content,
                tool_calls: resp.tool_calls.clone(),
                response_id: resp.response_id.clone(),
                turn_type: data.turn_type,
                ..Default::default()
            });
        }
    }
}

/// Depth-first topological order of `start`'s ancestors reachable through
/// `Full`-history edges only, ending with `start` itself.
fn topological_ancestors(state: &DAGExecutionState, start: &str) -> Vec<String> {
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    fn dfs(
        state: &DAGExecutionState,
        nid: &str,
        visited: &mut HashSet<String>,
        order: &mut Vec<String>,
    ) {
        if !visited.insert(nid.to_string()) {
            return;
        }
        for edge in state.incoming.get(nid).into_iter().flatten() {
            if edge.history_context == HistoryContext::Full {
                dfs(state, &edge.source_node_id, visited, order);
            }
        }
        order.push(nid.to_string());
    }
    dfs(state, start, &mut visited, &mut order);
    order
}
