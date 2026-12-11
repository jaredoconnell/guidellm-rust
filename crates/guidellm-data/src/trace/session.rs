//! Wait caps, session packing, copy placement, time scaling, and derived
//! between-turn delays.
//!
//! Caps run in unscaled trace seconds. Dataset copies apply wait caps per
//! copy, place the copy, then pack with shared state, then scale. Derived
//! `requeue_delay` values are computed from the final timeline.

use std::collections::HashMap;

use guidellm_schemas::{ConversationGraphData, ConversationTurnData};

/// Compress intra-session gaps, inter-session idle, pack overlap, then scale.
#[derive(Debug, Clone)]
pub struct SessionTiming {
    pub max_wait: Option<f64>,
    pub max_session_wait: Option<f64>,
    pub min_concurrent_sessions: Option<u64>,
    pub time_scale: f64,
    last_session_end: Option<f64>,
    first_session_start: Option<f64>,
    placed_session_ends: Vec<f64>,
}

impl SessionTiming {
    pub fn wait_only(max_wait: Option<f64>, max_session_wait: Option<f64>) -> Self {
        Self {
            max_wait,
            max_session_wait,
            min_concurrent_sessions: None,
            time_scale: 1.0,
            last_session_end: None,
            first_session_start: None,
            placed_session_ends: Vec::new(),
        }
    }

    pub fn pack_only(min_concurrent_sessions: Option<u64>) -> Self {
        Self {
            max_wait: None,
            max_session_wait: None,
            min_concurrent_sessions,
            time_scale: 1.0,
            last_session_end: None,
            first_session_start: None,
            placed_session_ends: Vec::new(),
        }
    }

    pub fn scale_only(time_scale: f64) -> Self {
        Self {
            max_wait: None,
            max_session_wait: None,
            min_concurrent_sessions: None,
            time_scale,
            last_session_end: None,
            first_session_start: None,
            placed_session_ends: Vec::new(),
        }
    }

    /// Apply both intra-session (`max_wait`) and inter-session (`max_session_wait`)
    /// gap compression to one graph's turn timestamps, if configured.
    pub fn apply_wait_caps(&mut self, graph: &mut ConversationGraphData) {
        if let Some(cap) = self.max_wait {
            compress_intra(graph, cap);
        }
        if let Some(cap) = self.max_session_wait {
            self.compress_inter(graph, cap);
        }
    }

    /// Shift this session earlier so at least `min_concurrent_sessions`
    /// sessions overlap at any point, packing sessions tighter together
    /// while preserving each session's internal relative timing.
    pub fn apply_pack(&mut self, graph: &mut ConversationGraphData) {
        let Some(target_count) = self.min_concurrent_sessions else {
            return;
        };
        let Some((session_start, session_end)) = session_bounds(graph) else {
            return;
        };
        if session_end == session_start {
            if self.first_session_start.is_none() {
                self.first_session_start = Some(session_start);
            }
            self.placed_session_ends.push(session_end);
            return;
        }
        let target_start = if self.placed_session_ends.is_empty() {
            self.first_session_start = Some(session_start);
            session_start
        } else if (self.placed_session_ends.len() as u64) < target_count {
            self.first_session_start.unwrap_or(session_start)
        } else {
            let idx = self.placed_session_ends.len() - target_count as usize;
            self.placed_session_ends[idx]
        };
        let new_start = session_start.min(target_start);
        shift_session(graph, session_start - new_start);
        self.placed_session_ends
            .push(new_start + (session_end - session_start));
    }

    /// Scale all timestamps and recorded durations by `time_scale` (applied
    /// last, after wait-cap compression and packing).
    pub fn apply_scale(&self, graph: &mut ConversationGraphData) {
        if self.time_scale == 1.0 {
            return;
        }
        for turn in &mut graph.turns {
            if let Some(ts) = timestamp(turn) {
                set_timestamp(turn, ts * self.time_scale);
            }
            if let Some(settings) = turn.settings.as_mut() {
                if let Some(duration) = settings.trace_duration {
                    settings.trace_duration = Some(duration * self.time_scale);
                }
                if let Some(think) = settings.think_time {
                    settings.think_time = Some(think * self.time_scale);
                }
            }
        }
    }

    /// Trim the idle gap between this session and the previous one down to
    /// `cap`, shifting the whole session earlier if the gap is too large.
    fn compress_inter(&mut self, graph: &mut ConversationGraphData, cap: f64) {
        let Some((session_start, mut session_end)) = session_bounds(graph) else {
            return;
        };
        if let Some(last_end) = self.last_session_end {
            let gap = session_start - last_end;
            if gap > cap {
                let trim = gap - cap;
                shift_session(graph, trim);
                session_end -= trim;
            }
        }
        self.last_session_end = Some(match self.last_session_end {
            None => session_end,
            Some(prev) => prev.max(session_end),
        });
    }
}

/// Trim any gap between consecutive turns (sorted by timestamp) within one
/// session down to `max_wait`, shifting later turns earlier cumulatively.
fn compress_intra(graph: &mut ConversationGraphData, max_wait: f64) {
    let mut timed: Vec<(f64, usize)> = graph
        .turns
        .iter()
        .enumerate()
        .filter_map(|(index, turn)| timestamp(turn).map(|ts| (ts, index)))
        .collect();
    timed.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut trim = 0.0;
    let mut last_ts: Option<f64> = None;
    for (timestamp, index) in timed {
        if let Some(last) = last_ts {
            let gap = timestamp - last;
            if gap > max_wait {
                trim += gap - max_wait;
            }
        }
        last_ts = Some(timestamp);
        set_timestamp(&mut graph.turns[index], timestamp - trim);
    }
}

pub fn shift_graph_timestamps(graph: &mut ConversationGraphData, offset: f64) {
    if offset == 0.0 {
        return;
    }
    for turn in &mut graph.turns {
        if let Some(ts) = timestamp(turn) {
            set_timestamp(turn, ts + offset);
        }
    }
}

pub fn graph_min_timestamp(graph: &ConversationGraphData) -> Option<f64> {
    graph.turns.iter().filter_map(timestamp).reduce(f64::min)
}

pub fn graph_max_timestamp(graph: &ConversationGraphData) -> Option<f64> {
    graph.turns.iter().filter_map(timestamp).reduce(f64::max)
}

/// Calculate each parent turn's `requeue_delay` from recorded trace gaps.
///
/// The DAG applies a completed parent's delay to its children, so each gap is
/// written on the parent turn. A gap runs from the latest recorded parent end
/// (`relative_timestamp + trace_duration`, missing duration = 0) to the child's
/// `relative_timestamp`. Only positive finite gaps are stored. A parent with
/// several children keeps its smallest positive gap, and an explicit
/// `settings.requeue_delay` is never overwritten.
///
/// Runs after wait caps, packing, and time scaling so the value matches the
/// emitted timeline.
pub(crate) fn calculate_requeue_delays(graph: &mut ConversationGraphData) {
    let index_by_id: HashMap<String, usize> = graph
        .turns
        .iter()
        .enumerate()
        .map(|(index, turn)| (turn.node_id.clone(), index))
        .collect();
    let mut gaps_by_parent: HashMap<String, f64> = HashMap::new();

    for child in &graph.turns {
        let Some(child_timestamp) = timestamp(child) else {
            continue;
        };
        let parent_ends: Vec<(&str, f64)> = child
            .parents
            .iter()
            .filter_map(|parent_ref| {
                let parent = graph
                    .turns
                    .get(*index_by_id.get(&parent_ref.parent_node_id)?)?;
                Some((
                    parent.node_id.as_str(),
                    timestamp(parent)? + duration(parent),
                ))
            })
            .collect();
        let Some(latest_end) = parent_ends.iter().map(|(_, end)| *end).reduce(f64::max) else {
            continue;
        };
        let gap = child_timestamp - latest_end;
        if !gap.is_finite() || gap <= 0.0 {
            continue;
        }
        for (parent_id, _) in parent_ends {
            gaps_by_parent
                .entry(parent_id.to_string())
                .and_modify(|existing| *existing = existing.min(gap))
                .or_insert(gap);
        }
    }

    for (parent_id, gap) in gaps_by_parent {
        let Some(index) = index_by_id.get(&parent_id).copied() else {
            continue;
        };
        let Some(parent) = graph.turns.get_mut(index) else {
            continue;
        };
        let explicit = parent
            .settings
            .as_ref()
            .and_then(|settings| settings.requeue_delay)
            .is_some();
        if !explicit {
            parent
                .settings
                .get_or_insert_with(Default::default)
                .requeue_delay = Some(gap);
        }
    }
}

fn session_bounds(graph: &ConversationGraphData) -> Option<(f64, f64)> {
    Some((graph_min_timestamp(graph)?, graph_max_timestamp(graph)?))
}

fn shift_session(graph: &mut ConversationGraphData, trim: f64) {
    if trim <= 0.0 {
        return;
    }
    for turn in &mut graph.turns {
        if let Some(ts) = timestamp(turn) {
            set_timestamp(turn, ts - trim);
        }
    }
}

fn timestamp(turn: &ConversationTurnData) -> Option<f64> {
    turn.settings.as_ref().and_then(|s| s.relative_timestamp)
}

fn duration(turn: &ConversationTurnData) -> f64 {
    turn.settings
        .as_ref()
        .and_then(|settings| settings.trace_duration)
        .unwrap_or(0.0)
}

fn set_timestamp(turn: &mut ConversationTurnData, value: f64) {
    let settings = turn.settings.get_or_insert_with(Default::default);
    settings.relative_timestamp = Some(value);
}

#[cfg(test)]
mod tests {
    use super::*;
    use guidellm_schemas::{ConversationParentRef, RequestSettings};

    fn turn(
        node_id: &str,
        parents: &[&str],
        timestamp: Option<f64>,
        trace_duration: Option<f64>,
    ) -> ConversationTurnData {
        ConversationTurnData {
            node_id: node_id.into(),
            agent_id: "default".into(),
            parents: parents
                .iter()
                .map(|parent| ConversationParentRef {
                    parent_node_id: (*parent).into(),
                    history_context: Default::default(),
                })
                .collect(),
            columns: serde_json::Map::new(),
            settings: Some(RequestSettings {
                relative_timestamp: timestamp,
                trace_duration,
                ..Default::default()
            }),
        }
    }

    fn chain(timestamps: &[f64], durations: &[f64]) -> ConversationGraphData {
        let turns = timestamps
            .iter()
            .zip(durations)
            .enumerate()
            .map(|(index, (timestamp, duration))| {
                let parents: Vec<String> = if index == 0 {
                    Vec::new()
                } else {
                    vec![format!("n{}", index - 1)]
                };
                let parent_refs: Vec<&str> = parents.iter().map(String::as_str).collect();
                turn(
                    &format!("n{index}"),
                    &parent_refs,
                    Some(*timestamp),
                    Some(*duration),
                )
            })
            .collect();
        ConversationGraphData {
            graph_id: None,
            turns,
        }
    }

    fn delay(graph: &ConversationGraphData, node_id: &str) -> Option<f64> {
        graph
            .turns
            .iter()
            .find(|turn| turn.node_id == node_id)
            .and_then(|turn| turn.settings.as_ref())
            .and_then(|settings| settings.requeue_delay)
    }

    /// Each gap is stored on the parent that unlocks the next turn.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn linear_chain_writes_delay_on_parent() {
        let mut graph = chain(&[0.0, 5.0, 12.0], &[1.0, 2.0, 3.0]);

        calculate_requeue_delays(&mut graph);

        assert_eq!(delay(&graph, "n0"), Some(4.0));
        assert_eq!(delay(&graph, "n1"), Some(5.0));
        assert_eq!(delay(&graph, "n2"), None);
    }

    /// A child that starts inside its parent's duration gets no delay.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn zero_and_negative_gaps_are_omitted() {
        let mut graph = chain(&[0.0, 3.0, 4.0], &[5.0, 1.0, 0.0]);

        calculate_requeue_delays(&mut graph);

        assert_eq!(delay(&graph, "n0"), None);
        assert_eq!(delay(&graph, "n1"), None);
    }

    /// Without durations, the full timestamp delta becomes the delay.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn missing_duration_uses_timestamp_gap() {
        let mut graph = ConversationGraphData {
            graph_id: None,
            turns: vec![
                turn("n0", &[], Some(0.0), None),
                turn("n1", &["n0"], Some(5.0), None),
            ],
        };

        calculate_requeue_delays(&mut graph);

        assert_eq!(delay(&graph, "n0"), Some(5.0));
    }

    /// A join gap is measured from the last recorded parent end.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn join_uses_latest_parent_end() {
        let mut graph = ConversationGraphData {
            graph_id: None,
            turns: vec![
                turn("a", &[], Some(0.0), Some(1.0)),
                turn("b", &[], Some(5.0), Some(2.0)),
                turn("j", &["a", "b"], Some(9.0), None),
            ],
        };

        calculate_requeue_delays(&mut graph);

        assert_eq!(delay(&graph, "a"), Some(2.0));
        assert_eq!(delay(&graph, "b"), Some(2.0));
    }

    /// A fork keeps the earliest branch's think time on the parent.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn fan_out_uses_smallest_positive_gap() {
        let mut graph = ConversationGraphData {
            graph_id: None,
            turns: vec![
                turn("p", &[], Some(0.0), Some(1.0)),
                turn("a", &["p"], Some(3.0), None),
                turn("b", &["p"], Some(9.0), None),
            ],
        };

        calculate_requeue_delays(&mut graph);

        assert_eq!(delay(&graph, "p"), Some(2.0));
    }

    /// An explicit requeue delay wins over a derived value.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn explicit_settings_delay_is_preserved() {
        let mut graph = chain(&[0.0, 5.0], &[1.0, 1.0]);
        graph.turns[0]
            .settings
            .get_or_insert_with(Default::default)
            .requeue_delay = Some(42.0);

        calculate_requeue_delays(&mut graph);

        assert_eq!(delay(&graph, "n0"), Some(42.0));
        assert_eq!(delay(&graph, "n1"), None);
    }

    /// A parent reference outside the graph does not produce a delay.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn dangling_parent_is_skipped() {
        let mut graph = ConversationGraphData {
            graph_id: None,
            turns: vec![turn("n0", &["missing"], Some(5.0), None)],
        };

        calculate_requeue_delays(&mut graph);

        assert_eq!(delay(&graph, "n0"), None);
    }

    /// Turn list order does not affect the derived parent delay.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn child_before_parent_is_order_independent() {
        let mut graph = ConversationGraphData {
            graph_id: None,
            turns: vec![
                turn("n1", &["n0"], Some(5.0), None),
                turn("n0", &[], Some(0.0), Some(1.0)),
            ],
        };

        calculate_requeue_delays(&mut graph);

        assert_eq!(delay(&graph, "n0"), Some(4.0));
    }

    /// A non-finite gap is never stored.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn non_finite_gap_is_omitted() {
        let mut graph = ConversationGraphData {
            graph_id: None,
            turns: vec![
                turn("n0", &[], Some(0.0), Some(1.0)),
                turn("n1", &["n0"], Some(f64::NAN), None),
            ],
        };

        calculate_requeue_delays(&mut graph);

        assert_eq!(delay(&graph, "n0"), None);
    }
}
