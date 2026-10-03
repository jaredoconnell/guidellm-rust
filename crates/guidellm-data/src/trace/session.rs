//! Wait caps, session packing, copy placement, and time scaling.
//!
//! Caps run in unscaled trace seconds. Dataset copies apply wait caps per
//! copy, place the copy, then pack with shared state, then scale.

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

fn set_timestamp(turn: &mut ConversationTurnData, value: f64) {
    let settings = turn.settings.get_or_insert_with(Default::default);
    settings.relative_timestamp = Some(value);
}
