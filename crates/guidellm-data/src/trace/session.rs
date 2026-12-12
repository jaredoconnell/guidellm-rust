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
    pub max_concurrent_sessions: Option<u64>,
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
            max_concurrent_sessions: None,
            time_scale: 1.0,
            last_session_end: None,
            first_session_start: None,
            placed_session_ends: Vec::new(),
        }
    }

    pub fn pack_only(
        min_concurrent_sessions: Option<u64>,
        max_concurrent_sessions: Option<u64>,
    ) -> Self {
        Self {
            max_wait: None,
            max_session_wait: None,
            min_concurrent_sessions,
            max_concurrent_sessions,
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
            max_concurrent_sessions: None,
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

    /// Place this session on shared lanes for min/max concurrent limits.
    ///
    /// The first `min` sessions start together when min is set; each later
    /// session may start when session `i - min` ends, but not later than its
    /// current start. When max is set, session `i` starts no earlier than
    /// session `i - max` ends. Min pull runs before max delay. Sessions with no
    /// recorded duration and no timestamp spread are not shifted, but still
    /// consume a placement slot.
    pub fn apply_pack(&mut self, graph: &mut ConversationGraphData) {
        if self.min_concurrent_sessions.is_none() && self.max_concurrent_sessions.is_none() {
            return;
        }
        // Immutable pass: occupancy bounds must be computed before any mutation.
        let Some((session_start, session_end)) = session_occupancy_bounds(graph) else {
            return;
        };
        if session_end == session_start {
            // Instantaneous (single-turn, zero-duration) session: packing cannot
            // overlap without collapsing distinct arrivals. Leave the start.
            if self.first_session_start.is_none() {
                self.first_session_start = Some(session_start);
            }
            self.placed_session_ends.push(session_end);
            return;
        }

        let mut new_start = self.packed_session_start(session_start);
        if new_start < session_start {
            // relative_timestamp is non-negative, so cap the pull at the
            // session's earliest raw timestamp instead of producing negatives.
            let earliest_raw = graph_min_timestamp(graph).unwrap_or(0.0);
            let shift = (session_start - new_start).min(earliest_raw.max(0.0));
            if shift > 0.0 {
                shift_session(graph, shift);
            }
            new_start = session_start - shift;
        } else if new_start > session_start {
            shift_graph_timestamps(graph, new_start - session_start);
        }

        let duration = session_end - session_start;
        self.placed_session_ends.push(new_start + duration);
    }

    /// Compute the packed start for a non-instantaneous session. Min pull runs
    /// first, then max delay.
    fn packed_session_start(&mut self, session_start: f64) -> f64 {
        let mut new_start = session_start;
        if let Some(min_count) = self.min_concurrent_sessions {
            if self.placed_session_ends.is_empty() {
                self.first_session_start = Some(session_start);
            } else {
                let min_target = if (self.placed_session_ends.len() as u64) < min_count {
                    self.first_session_start.unwrap_or(session_start)
                } else {
                    self.placed_session_ends[self.placed_session_ends.len() - min_count as usize]
                };
                new_start = new_start.min(min_target);
            }
        }
        if let Some(max_count) = self.max_concurrent_sessions {
            if self.placed_session_ends.len() as u64 >= max_count {
                // Lanes are indexed by placement order, not earliest free end,
                // so unequal durations can wait longer than strictly necessary.
                let max_target =
                    self.placed_session_ends[self.placed_session_ends.len() - max_count as usize];
                new_start = new_start.max(max_target);
            }
        }
        new_start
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

/// Earliest effective start and idle-gap completion time for one session.
///
/// Port of upstream `_session_occupancy_bounds`. Runs a monotone fixpoint over
/// parent dependencies: one pass per turn covers the longest chain even when
/// children precede parents; a malformed cycle stops silently at the bound
/// `len + 1` iterations, exactly like upstream.
fn session_occupancy_bounds(graph: &ConversationGraphData) -> Option<(f64, f64)> {
    let turns_by_id: HashMap<&str, &ConversationTurnData> = graph
        .turns
        .iter()
        .map(|turn| (turn.node_id.as_str(), turn))
        .collect();
    let mut completions: HashMap<&str, f64> = HashMap::new();
    let mut starts: HashMap<&str, f64> = HashMap::new();

    for _ in 0..=graph.turns.len() {
        let mut changed = false;
        for turn in &graph.turns {
            let Some(turn_start) = timestamp(turn) else {
                continue;
            };
            let effective_start = idle_gap_turn_start(turn, turn_start, &turns_by_id, &completions);
            starts.insert(turn.node_id.as_str(), effective_start);
            let completion = effective_start + duration(turn);
            if completions
                .get(turn.node_id.as_str())
                .is_none_or(|previous| completion > *previous)
            {
                completions.insert(turn.node_id.as_str(), completion);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let timestamps: Vec<f64> = graph.turns.iter().filter_map(timestamp).collect();
    if timestamps.is_empty() {
        return None;
    }
    let session_start = starts
        .values()
        .copied()
        .reduce(f64::min)
        .or_else(|| timestamps.into_iter().reduce(f64::min))?;
    let session_end = completions
        .values()
        .copied()
        .reduce(f64::max)
        .unwrap_or(session_start);
    Some((session_start, session_end))
}

/// Earliest start for `turn` given parent completions on the trace timeline.
/// Port of upstream `_idle_gap_turn_start`.
fn idle_gap_turn_start(
    turn: &ConversationTurnData,
    turn_start: f64,
    turns_by_id: &HashMap<&str, &ConversationTurnData>,
    completions: &HashMap<&str, f64>,
) -> f64 {
    if turn.parents.is_empty() {
        return turn_start;
    }
    let mut parent_starts = Vec::new();
    for parent in &turn.parents {
        let Some(parent_turn) = turns_by_id.get(parent.parent_node_id.as_str()) else {
            continue;
        };
        let Some(parent_start) = timestamp(parent_turn) else {
            continue;
        };
        let Some(parent_completion) = completions.get(parent.parent_node_id.as_str()).copied()
        else {
            continue;
        };
        let gap = turn_start - parent_start - duration(parent_turn);
        parent_starts.push(parent_completion + gap.max(0.0));
    }
    parent_starts
        .into_iter()
        .reduce(f64::max)
        .unwrap_or(turn_start)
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

    /// Sessions whose turns are independent (no parent links).
    fn timed(timestamps: &[f64], durations: &[f64]) -> ConversationGraphData {
        let turns = timestamps
            .iter()
            .zip(durations)
            .enumerate()
            .map(|(index, (timestamp, duration))| {
                turn(&format!("n{index}"), &[], Some(*timestamp), Some(*duration))
            })
            .collect();
        ConversationGraphData {
            graph_id: None,
            turns,
        }
    }

    fn graph_timestamps(graph: &ConversationGraphData) -> Vec<Option<f64>> {
        graph.turns.iter().map(timestamp).collect()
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

    fn assert_timestamps(graph: &ConversationGraphData, expected: &[f64]) {
        let actual = graph_timestamps(graph);
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            let actual = actual.expect("timestamp");
            assert!(
                (actual - expected).abs() < 1e-9,
                "expected {expected}, got {actual}"
            );
        }
    }

    /// max staggers equal sessions that all start together into waves of N.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_staggers_equal_sessions_starting_together() {
        let mut sessions: Vec<ConversationGraphData> =
            (0..4).map(|_| timed(&[0.0, 10.0], &[0.0, 0.0])).collect();
        let mut timing = SessionTiming::pack_only(None, Some(2));
        for session in &mut sessions {
            timing.apply_pack(session);
        }

        assert_timestamps(&sessions[0], &[0.0, 10.0]);
        assert_timestamps(&sessions[1], &[0.0, 10.0]);
        assert_timestamps(&sessions[2], &[10.0, 20.0]);
        assert_timestamps(&sessions[3], &[10.0, 20.0]);
    }

    /// Sessions already within the max cap keep their original starts.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_does_not_delay_when_overlap_below_cap() {
        let mut first = timed(&[0.0, 40.0], &[0.0, 0.0]);
        let mut second = timed(&[0.0, 10.0], &[0.0, 0.0]);
        let mut timing = SessionTiming::pack_only(None, Some(2));
        timing.apply_pack(&mut first);
        timing.apply_pack(&mut second);

        assert_timestamps(&first, &[0.0, 40.0]);
        assert_timestamps(&second, &[0.0, 10.0]);
    }

    /// Delaying shifts a max-capped session as a unit.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_preserves_intra_session_spacing() {
        let mut first = timed(&[0.0, 10.0], &[0.0, 0.0]);
        let mut second = timed(&[0.0, 5.0, 10.0], &[0.0, 0.0, 0.0]);
        let mut timing = SessionTiming::pack_only(None, Some(1));
        timing.apply_pack(&mut first);
        timing.apply_pack(&mut second);

        assert_timestamps(&second, &[10.0, 15.0, 20.0]);
    }

    /// Unset limits leave every session start unchanged.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn pack_unset_is_noop() {
        let mut first = timed(&[0.0, 10.0], &[0.0, 0.0]);
        let mut second = timed(&[0.0, 10.0], &[0.0, 0.0]);
        let mut timing = SessionTiming::pack_only(None, None);
        timing.apply_pack(&mut first);
        timing.apply_pack(&mut second);

        assert_timestamps(&first, &[0.0, 10.0]);
        assert_timestamps(&second, &[0.0, 10.0]);
    }

    /// Zero-duration single-turn sessions keep distinct arrivals under max.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_does_not_collapse_zero_duration_sessions() {
        let mut sessions: Vec<ConversationGraphData> = [0.0, 0.5, 0.0, 0.5]
            .iter()
            .map(|timestamp| timed(&[*timestamp], &[0.0]))
            .collect();
        let mut timing = SessionTiming::pack_only(None, Some(2));
        for session in &mut sessions {
            timing.apply_pack(session);
        }

        assert_timestamps(&sessions[0], &[0.0]);
        assert_timestamps(&sessions[1], &[0.5]);
        assert_timestamps(&sessions[2], &[0.0]);
        assert_timestamps(&sessions[3], &[0.5]);
    }

    /// Single-turn sessions with a recorded duration hold their lane.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_staggers_single_turn_sessions_by_recorded_duration() {
        let mut sessions: Vec<ConversationGraphData> =
            (0..4).map(|_| timed(&[0.0], &[10.0])).collect();
        let mut timing = SessionTiming::pack_only(None, Some(2));
        for session in &mut sessions {
            timing.apply_pack(session);
        }

        assert_timestamps(&sessions[0], &[0.0]);
        assert_timestamps(&sessions[1], &[0.0]);
        assert_timestamps(&sessions[2], &[10.0]);
        assert_timestamps(&sessions[3], &[10.0]);
    }

    /// A serial chain at one timestamp holds its lane for the summed duration.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_holds_lane_for_serial_chain_with_equal_timestamps() {
        let mut first = chain(&[0.0, 0.0], &[5.0, 3.0]);
        let mut second = timed(&[0.0], &[1.0]);
        let mut timing = SessionTiming::pack_only(None, Some(1));
        timing.apply_pack(&mut first);
        timing.apply_pack(&mut second);

        assert_timestamps(&second, &[8.0]);
    }

    /// Parallel branches extend occupancy to the longest completion time.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_holds_lane_for_longest_parallel_branch() {
        let mut first = ConversationGraphData {
            graph_id: None,
            turns: vec![
                turn("root", &[], Some(0.0), Some(2.0)),
                turn("left", &["root"], Some(10.0), Some(5.0)),
                turn("right", &["root"], Some(10.0), Some(8.0)),
            ],
        };
        let mut second = timed(&[0.0], &[1.0]);
        let mut timing = SessionTiming::pack_only(None, Some(1));
        timing.apply_pack(&mut first);
        timing.apply_pack(&mut second);

        assert_timestamps(&second, &[18.0]);
    }

    /// The occupancy fixpoint converges when children precede parents.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_holds_lane_for_reversed_parent_chain() {
        let mut first = chain(&[0.0, 0.0], &[5.0, 3.0]);
        first.turns.reverse();
        let mut second = timed(&[0.0], &[1.0]);
        let mut timing = SessionTiming::pack_only(None, Some(1));
        timing.apply_pack(&mut first);
        timing.apply_pack(&mut second);

        assert_timestamps(&second, &[8.0]);
    }

    /// Lane order follows placement, so a third session waits for the first.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_waits_for_insertion_lane_predecessor_with_unequal_durations() {
        let mut sessions = vec![
            timed(&[0.0], &[100.0]),
            timed(&[0.0], &[1.0]),
            timed(&[0.0], &[1.0]),
        ];
        let mut timing = SessionTiming::pack_only(None, Some(2));
        for session in &mut sessions {
            timing.apply_pack(session);
        }

        assert_timestamps(&sessions[2], &[100.0]);
    }

    /// min packs a sequential trace onto N lanes.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn min_pulls_sequential_trace() {
        let mut sessions = vec![
            timed(&[0.0, 10.0], &[0.0, 0.0]),
            timed(&[20.0, 30.0], &[0.0, 0.0]),
            timed(&[40.0, 50.0], &[0.0, 0.0]),
        ];
        let mut timing = SessionTiming::pack_only(Some(2), Some(4));
        for session in &mut sessions {
            timing.apply_pack(session);
        }

        assert_timestamps(&sessions[0], &[0.0, 10.0]);
        assert_timestamps(&sessions[1], &[0.0, 10.0]);
        assert_timestamps(&sessions[2], &[10.0, 20.0]);
    }

    /// max staggers simultaneous sessions after the min pull has run.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn max_delays_simultaneous_trace() {
        let mut sessions: Vec<ConversationGraphData> =
            (0..5).map(|_| timed(&[0.0, 10.0], &[0.0, 0.0])).collect();
        let mut timing = SessionTiming::pack_only(Some(2), Some(4));
        for session in &mut sessions {
            timing.apply_pack(session);
        }

        for session in &sessions[..4] {
            assert_timestamps(session, &[0.0, 10.0]);
        }
        assert_timestamps(&sessions[4], &[10.0, 20.0]);
    }

    /// min holds a lane until the recorded idle-gap completion.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn min_holds_lane_until_recorded_completion() {
        let mut first = chain(&[0.0, 10.0], &[5.0, 5.0]);
        let mut second = chain(&[100.0, 110.0], &[5.0, 5.0]);
        let mut timing = SessionTiming::pack_only(Some(1), None);
        timing.apply_pack(&mut first);
        timing.apply_pack(&mut second);

        assert_timestamps(&second, &[15.0, 25.0]);
    }

    /// The min pull never makes timestamps negative.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn min_earlier_shift_is_clamped_at_zero() {
        let mut first = timed(&[0.0], &[1.0]);
        let mut second = ConversationGraphData {
            graph_id: None,
            turns: vec![
                turn("n0", &[], Some(5.0), Some(1.0)),
                turn("n1", &["n0"], Some(2.0), Some(1.0)),
            ],
        };
        let mut timing = SessionTiming::pack_only(Some(1), None);
        timing.apply_pack(&mut first);
        timing.apply_pack(&mut second);

        assert_timestamps(&second, &[3.0, 0.0]);
    }

    /// A later copy fills an open lane under min.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn pack_after_copy_placement_min_fills_open_lanes() {
        let mut first = timed(&[0.0, 10.0], &[0.0, 0.0]);
        let mut second = timed(&[0.0, 10.0], &[0.0, 0.0]);
        let mut timing = SessionTiming::pack_only(Some(2), None);
        timing.apply_pack(&mut first);
        shift_graph_timestamps(&mut second, 10.0);
        timing.apply_pack(&mut second);

        assert_timestamps(&first, &[0.0, 10.0]);
        assert_timestamps(&second, &[0.0, 10.0]);
    }

    /// A later copy placed at the prior end is delayed when max is one.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn pack_after_copy_placement_max_delays() {
        let mut first = timed(&[0.0, 10.0], &[0.0, 0.0]);
        let mut second = timed(&[0.0, 10.0], &[0.0, 0.0]);
        let mut timing = SessionTiming::pack_only(None, Some(1));
        timing.apply_pack(&mut first);
        shift_graph_timestamps(&mut second, 10.0);
        timing.apply_pack(&mut second);

        assert_timestamps(&first, &[0.0, 10.0]);
        assert_timestamps(&second, &[10.0, 20.0]);
    }
}
