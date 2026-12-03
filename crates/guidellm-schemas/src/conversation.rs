use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

use crate::{GenerationRequest, HistoryContext, RequestInfo, RequestSettings};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationParentRef {
    pub parent_node_id: String,
    #[serde(default)]
    pub history_context: HistoryContext,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationTurnData {
    pub node_id: String,
    #[serde(default = "default_agent")]
    pub agent_id: String,
    #[serde(default)]
    pub parents: Vec<ConversationParentRef>,
    #[serde(default)]
    pub columns: serde_json::Map<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<RequestSettings>,
}

fn default_agent() -> String {
    "default".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationGraphData {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_id: Option<String>,
    pub turns: Vec<ConversationTurnData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationEdge {
    pub source_node_id: String,
    pub target_node_id: String,
    #[serde(default)]
    pub history_context: HistoryContext,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationNode {
    pub node_id: String,
    pub agent_id: String,
    pub request: GenerationRequest,
    #[serde(default)]
    pub settings: RequestSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationGraph {
    pub graph_id: String,
    pub nodes: IndexMap<String, ConversationNode>,
    #[serde(default)]
    pub edges: Vec<ConversationEdge>,
    #[serde(default)]
    pub request_infos: IndexMap<String, RequestInfo>,
}

#[derive(Debug, Error)]
pub enum GraphError {
    #[error("edge endpoint '{0}' not in nodes")]
    MissingNode(String),
    #[error("node '{0}' has {1} 'full' incoming edges; at most one allowed")]
    MultipleFullParents(String, usize),
    #[error("conversation graph contains a cycle")]
    Cycle,
    #[error("duplicate node_id values in ConversationGraphData")]
    DuplicateNodeIds,
}

impl ConversationGraph {
    /// Nodes with no incoming edge — entry points for scheduling a conversation.
    pub fn root_node_ids(&self) -> Vec<String> {
        let incoming: std::collections::HashSet<&str> = self
            .edges
            .iter()
            .map(|e| e.target_node_id.as_str())
            .collect();
        self.nodes
            .keys()
            .filter(|nid| !incoming.contains(nid.as_str()))
            .cloned()
            .collect()
    }

    /// Kahn topological order, matching upstream `preceding_nodes` indices.
    ///
    /// Roots are visited in node insertion order; callers must have validated
    /// the graph is acyclic first.
    pub fn topological_order(&self) -> Vec<String> {
        let mut in_degree: IndexMap<&str, usize> =
            self.nodes.keys().map(|key| (key.as_str(), 0)).collect();
        let mut children: IndexMap<&str, Vec<&str>> = self
            .nodes
            .keys()
            .map(|key| (key.as_str(), Vec::new()))
            .collect();
        for edge in &self.edges {
            if let Some(degree) = in_degree.get_mut(edge.target_node_id.as_str()) {
                *degree += 1;
            }
            if let Some(list) = children.get_mut(edge.source_node_id.as_str()) {
                list.push(edge.target_node_id.as_str());
            }
        }
        let mut queue: std::collections::VecDeque<&str> = in_degree
            .iter()
            .filter(|(_, degree)| **degree == 0)
            .map(|(node, _)| *node)
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(node) = queue.pop_front() {
            order.push(node.to_string());
            if let Some(list) = children.get(node) {
                for child in list {
                    if let Some(degree) = in_degree.get_mut(child) {
                        *degree -= 1;
                        if *degree == 0 {
                            queue.push_back(child);
                        }
                    }
                }
            }
        }
        order
    }

    /// Check edge endpoints exist, each node has at most one `Full`-history
    /// parent (a branch/merge invariant), and the graph is acyclic (via Kahn's
    /// algorithm) so turns can be scheduled in dependency order.
    pub fn validate(&self) -> Result<(), GraphError> {
        let node_ids: std::collections::HashSet<&str> =
            self.nodes.keys().map(|s| s.as_str()).collect();
        for edge in &self.edges {
            if !node_ids.contains(edge.source_node_id.as_str()) {
                return Err(GraphError::MissingNode(edge.source_node_id.clone()));
            }
            if !node_ids.contains(edge.target_node_id.as_str()) {
                return Err(GraphError::MissingNode(edge.target_node_id.clone()));
            }
        }

        let mut full_parent_count: IndexMap<&str, usize> =
            self.nodes.keys().map(|k| (k.as_str(), 0usize)).collect();
        let mut in_degree: IndexMap<&str, usize> =
            self.nodes.keys().map(|k| (k.as_str(), 0usize)).collect();
        let mut children: IndexMap<&str, Vec<&str>> = self
            .nodes
            .keys()
            .map(|k| (k.as_str(), Vec::new()))
            .collect();

        // `in_degree`/`children`/`full_parent_count` are keyed from `self.nodes`,
        // the same universe just validated above, so every edge endpoint is present.
        for edge in &self.edges {
            *in_degree
                .get_mut(edge.target_node_id.as_str())
                .expect("edge target validated against node_ids above") += 1;
            children
                .get_mut(edge.source_node_id.as_str())
                .expect("edge source validated against node_ids above")
                .push(edge.target_node_id.as_str());
            if edge.history_context == HistoryContext::Full {
                *full_parent_count
                    .get_mut(edge.target_node_id.as_str())
                    .expect("edge target validated against node_ids above") += 1;
            }
        }

        for (nid, count) in &full_parent_count {
            if *count > 1 {
                return Err(GraphError::MultipleFullParents((*nid).to_string(), *count));
            }
        }

        // Kahn acyclicity
        let mut queue: std::collections::VecDeque<&str> = in_degree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(k, _)| *k)
            .collect();
        let mut visited = 0usize;
        while let Some(nid) = queue.pop_front() {
            visited += 1;
            for child in children.get(nid).into_iter().flatten() {
                let d = in_degree
                    .get_mut(*child)
                    .expect("child came from children, keyed from the same node set");
                *d -= 1;
                if *d == 0 {
                    queue.push_back(*child);
                }
            }
        }
        if visited != self.nodes.len() {
            return Err(GraphError::Cycle);
        }
        Ok(())
    }

    /// Build a runtime graph from interchange data + finalized requests per turn.
    pub fn from_turns(
        graph_id: Option<String>,
        turns: Vec<(ConversationTurnData, GenerationRequest)>,
    ) -> Result<Self, GraphError> {
        let mut nodes = IndexMap::new();
        let mut edges = Vec::new();
        let mut seen = std::collections::HashSet::new();
        // Built alongside `edges` below instead of in a second pass over them.
        let mut parent_map: IndexMap<String, Vec<String>> = IndexMap::new();

        for (turn, request) in turns {
            if !seen.insert(turn.node_id.clone()) {
                return Err(GraphError::DuplicateNodeIds);
            }
            let parents_for_node = parent_map.entry(turn.node_id.clone()).or_default();
            for parent in &turn.parents {
                parents_for_node.push(parent.parent_node_id.clone());
                edges.push(ConversationEdge {
                    source_node_id: parent.parent_node_id.clone(),
                    target_node_id: turn.node_id.clone(),
                    history_context: parent.history_context,
                });
            }
            nodes.insert(
                turn.node_id.clone(),
                ConversationNode {
                    node_id: turn.node_id.clone(),
                    agent_id: turn.agent_id,
                    request,
                    settings: turn.settings.unwrap_or_default(),
                },
            );
        }

        let graph_id = graph_id.unwrap_or_else(|| Uuid::new_v4().to_string());

        let mut graph = Self {
            graph_id,
            nodes,
            edges,
            request_infos: IndexMap::new(),
        };
        graph.validate()?;

        let preceding: IndexMap<String, u64> = graph
            .topological_order()
            .into_iter()
            .enumerate()
            .map(|(index, node_id)| (node_id, index as u64))
            .collect();
        let mut request_infos = IndexMap::new();
        for (nid, node) in &graph.nodes {
            let mut info = RequestInfo::new_for_node(nid);
            info.request_id = node.request.request_id.clone();
            info.conversation_id = Some(graph.graph_id.clone());
            info.node_id = Some(nid.clone());
            info.agent_id = Some(node.agent_id.clone());
            info.parent_node_ids = parent_map.get(nid).cloned().unwrap_or_default();
            info.preceding_nodes = preceding.get(nid).copied().unwrap_or(0);
            info.settings = node.settings.clone();
            info.status = crate::RequestStatus::Queued;
            request_infos.insert(nid.clone(), info);
        }
        graph.request_infos = request_infos;
        Ok(graph)
    }
}
