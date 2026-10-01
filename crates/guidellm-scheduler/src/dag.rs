//! DAG execution state and history assembly (port of Python scheduler/dag.py).

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{SystemTime, UNIX_EPOCH};

use guidellm_backend::HistoryMessage;
use guidellm_schemas::{
    ConversationEdge, ConversationGraph, GenerationRequest, GenerationResponse, HistoryContext,
};

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Clone)]
pub struct CompletedNodeData {
    pub request: GenerationRequest,
    pub response: Option<GenerationResponse>,
}

pub struct DAGExecutionState {
    graph: ConversationGraph,
    incoming: HashMap<String, Vec<ConversationEdge>>,
    outgoing: HashMap<String, Vec<ConversationEdge>>,
    remaining_parents: HashMap<String, usize>,
    available_after: HashMap<String, f64>,
    completed: HashMap<String, CompletedNodeData>,
    in_progress: HashSet<String>,
    aborted: bool,
}

impl DAGExecutionState {
    pub fn new(graph: ConversationGraph) -> Self {
        let mut incoming: HashMap<String, Vec<ConversationEdge>> = graph
            .nodes
            .keys()
            .map(|k| (k.clone(), Vec::new()))
            .collect();
        let mut outgoing: HashMap<String, Vec<ConversationEdge>> = graph
            .nodes
            .keys()
            .map(|k| (k.clone(), Vec::new()))
            .collect();
        let mut parent_count: HashMap<String, usize> =
            graph.nodes.keys().map(|k| (k.clone(), 0usize)).collect();

        for edge in &graph.edges {
            incoming
                .get_mut(&edge.target_node_id)
                .unwrap()
                .push(edge.clone());
            outgoing
                .get_mut(&edge.source_node_id)
                .unwrap()
                .push(edge.clone());
            *parent_count.get_mut(&edge.target_node_id).unwrap() += 1;
        }

        let available_after = graph.nodes.keys().map(|k| (k.clone(), 0.0)).collect();
        Self {
            remaining_parents: parent_count,
            graph,
            incoming,
            outgoing,
            available_after,
            completed: HashMap::new(),
            in_progress: HashSet::new(),
            aborted: false,
        }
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

    pub fn next_node_ready_at(&self) -> Option<(String, f64)> {
        if self.aborted {
            return None;
        }
        let now = now();
        let mut earliest_delayed: Option<(String, f64)> = None;
        for nid in self.graph.nodes.keys() {
            if self.completed.contains_key(nid)
                || self.in_progress.contains(nid)
                || self.remaining_parents[nid] != 0
            {
                continue;
            }
            let ready_at = self.available_after[nid];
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

    pub fn claim_node(&mut self, node_id: &str) -> Result<(), String> {
        if !self.graph.nodes.contains_key(node_id) {
            return Err(format!("Node '{node_id}' not in graph"));
        }
        if self.completed.contains_key(node_id) || self.in_progress.contains(node_id) {
            return Err(format!("Node '{node_id}' is not claimable"));
        }
        if self.remaining_parents[node_id] != 0 {
            return Err(format!("Node '{node_id}' still has unmet parents"));
        }
        if now() < self.available_after[node_id] {
            return Err(format!("Node '{node_id}' is still time-gated"));
        }
        self.in_progress.insert(node_id.to_string());
        Ok(())
    }

    pub fn mark_completed(
        &mut self,
        node_id: &str,
        request: GenerationRequest,
        response: Option<GenerationResponse>,
    ) -> Vec<String> {
        self.completed
            .insert(node_id.to_string(), CompletedNodeData { request, response });
        self.in_progress.remove(node_id);

        let delay = self
            .graph
            .nodes
            .get(node_id)
            .and_then(|n| n.settings.requeue_delay)
            .unwrap_or(0.0);
        let unlock_at = now() + delay;

        let mut newly_ready = Vec::new();
        let outgoing = self.outgoing.get(node_id).cloned().unwrap_or_default();
        for edge in outgoing {
            let child = edge.target_node_id;
            let rem = self.remaining_parents.get_mut(&child).unwrap();
            *rem -= 1;
            if *rem == 0 && !self.completed.contains_key(&child) {
                let completed_at = now();
                if let Some(info) = self.graph.request_infos.get_mut(&child) {
                    // Think time stays on available_after and is not predecessor delay.
                    info.timings.predecessor_completed = Some(completed_at);
                }
                let entry = self.available_after.get_mut(&child).unwrap();
                *entry = (*entry).max(unlock_at);
                newly_ready.push(child);
            }
        }
        newly_ready
    }

    /// Assemble chat history for a node using edge history_context semantics.
    /// Path-depth turn index matching Python `DAGExecutionState.compute_turn_index`.
    pub fn compute_turn_index(&self, node_id: &str) -> u64 {
        use std::collections::HashMap;
        let mut memo: HashMap<String, u64> = HashMap::new();

        fn depth(state: &DAGExecutionState, nid: &str, memo: &mut HashMap<String, u64>) -> u64 {
            if let Some(v) = memo.get(nid) {
                return *v;
            }
            let mut contributions = Vec::new();
            for edge in state.incoming.get(nid).into_iter().flatten() {
                match edge.history_context {
                    HistoryContext::New => {}
                    HistoryContext::Last => contributions.push(1),
                    HistoryContext::Full => {
                        contributions.push(depth(state, &edge.source_node_id, memo) + 1)
                    }
                }
            }
            let result = contributions.into_iter().max().unwrap_or(0);
            memo.insert(nid.to_string(), result);
            result
        }

        depth(self, node_id, &mut memo)
    }

    pub fn assemble_history(&self, node_id: &str) -> Vec<HistoryMessage> {
        let mut messages = Vec::new();
        let incoming = self.incoming.get(node_id).cloned().unwrap_or_default();

        for edge in &incoming {
            match edge.history_context {
                HistoryContext::New => {
                    // Fresh context — no history from this parent.
                }
                HistoryContext::Last => {
                    if let Some(data) = self.completed.get(&edge.source_node_id) {
                        append_pair(&mut messages, data);
                    }
                }
                HistoryContext::Full => {
                    let mut walk = VecDeque::new();
                    let mut visited = HashSet::new();
                    walk.push_back(edge.source_node_id.clone());
                    let mut chain = Vec::new();
                    while let Some(nid) = walk.pop_front() {
                        if !visited.insert(nid.clone()) {
                            continue;
                        }
                        chain.push(nid.clone());
                        for parent_edge in self.incoming.get(&nid).into_iter().flatten() {
                            if parent_edge.history_context == HistoryContext::Full {
                                walk.push_back(parent_edge.source_node_id.clone());
                            } else if parent_edge.history_context == HistoryContext::Last {
                                // Boundary: include only that parent's pair later via chain order.
                                if let Some(data) = self.completed.get(&parent_edge.source_node_id)
                                {
                                    // Insert at front of this segment after walk.
                                    chain.push(format!("__last__:{}", parent_edge.source_node_id));
                                    let _ = data;
                                }
                            }
                        }
                    }
                    // Replay in chronological order: reverse discovery then append pairs.
                    // Prefer topological order among ancestors.
                    let ordered = topological_ancestors(self, &edge.source_node_id);
                    for nid in ordered {
                        if let Some(data) = self.completed.get(&nid) {
                            append_pair(&mut messages, data);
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
                                append_pair(&mut messages, data);
                            }
                        }
                    }
                }
            }
        }
        messages
    }
}

fn append_pair(messages: &mut Vec<HistoryMessage>, data: &CompletedNodeData) {
    // Recorded transcripts already include the user side. `text` is the same
    // content in that case, so emitting both would duplicate the turn.
    if let Some(recorded) = &data.request.messages {
        for value in recorded {
            if let Some(message) = guidellm_backend::history_from_recorded(value) {
                messages.push(message);
            }
        }
    } else if let Some(text) = &data.request.text {
        messages.push(HistoryMessage {
            role: "user".into(),
            content: text.clone(),
            ..Default::default()
        });
    }
    if let Some(resp) = &data.response {
        for injected in &resp.injected_tool_messages {
            messages.push(HistoryMessage {
                role: "tool".into(),
                content: injected.content.clone(),
                tool_call_id: Some(injected.tool_call_id.clone()),
                ..Default::default()
            });
        }
        if resp.text.is_some() || resp.tool_calls.is_some() || resp.response_id.is_some() {
            messages.push(HistoryMessage {
                role: "assistant".into(),
                content: resp.text.clone().unwrap_or_default(),
                tool_calls: resp.tool_calls.clone(),
                response_id: resp.response_id.clone(),
                ..Default::default()
            });
        }
    }
}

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
