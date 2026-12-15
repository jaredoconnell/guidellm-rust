//! Format plugins. Each one turns raw rows into conversation graphs.
//! Timing (wait, pack, scale, copies) is applied later and is format-agnostic.

use guidellm_config::{
    HashIdScope, MooncakeTraceArgs, OtelHistory, OtelTraceArgs, TraceDataArgs, WekaTraceArgs,
};
use guidellm_schemas::{
    ConversationGraphData, ConversationParentRef, ConversationTurnData, GenerationRequest,
    HistoryContext, IntegerRangeSampler, RequestSettings, TurnType,
};
use guidellm_tokenizer::Tokenizer;
use std::time::Instant;

use serde_json::{Map, Value};
use tracing::{info, warn};

use crate::filler::{open_filler, FakerBudget};
use crate::load_progress::{report_load_status, should_log_periodic_progress, LoadStatus};
use crate::trace::prompt::{BlockTail, HashPromptBuilder};
use crate::DataError;

pub struct BuiltGraph {
    pub data: ConversationGraphData,
    pub requests: Vec<GenerationRequest>,
}

fn turn(
    node_id: impl Into<String>,
    agent_id: impl Into<String>,
    parents: Vec<ConversationParentRef>,
    relative: f64,
    duration: Option<f64>,
    think_time: Option<f64>,
) -> ConversationTurnData {
    ConversationTurnData {
        node_id: node_id.into(),
        agent_id: agent_id.into(),
        parents,
        columns: Map::new(),
        settings: Some(RequestSettings {
            relative_timestamp: Some(relative),
            requeue_delay: None,
            trace_duration: duration,
            think_time,
        }),
    }
}

fn num(row: &Map<String, Value>, key: &str) -> Result<f64, DataError> {
    row.get(key)
        .and_then(Value::as_f64)
        .or_else(|| {
            row.get(key)
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse().ok())
        })
        .ok_or_else(|| DataError::Message(format!("missing numeric column '{key}'")))
}

fn u64_col(row: &Map<String, Value>, key: &str) -> Result<u64, DataError> {
    let n = num(row, key)?;
    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
        return Err(DataError::Message(format!(
            "trace token counts must be finite non-negative integers, got {key}={n}"
        )));
    }
    Ok(n as u64)
}

fn optional_num(row: &Map<String, Value>, key: &str) -> Option<f64> {
    let value = row.get(key)?;
    match value {
        Value::Number(n) => n.as_f64().filter(|n| n.is_finite()),
        Value::String(s) => s.trim().parse().ok().filter(|n: &f64| n.is_finite()),
        _ => None,
    }
}

fn duration_of(row: &Map<String, Value>, column: &str) -> Option<f64> {
    optional_num(row, column)
}

/// WEKA records request duration as `api_time` when the configured duration
/// column is absent.
fn weka_duration(row: &Map<String, Value>, column: &str) -> Option<f64> {
    duration_of(row, column).or_else(|| optional_num(row, "api_time"))
}

pub fn trace_synthetic(
    rows: &[Map<String, Value>],
    cfg: &TraceDataArgs,
    tokenizer: &dyn Tokenizer,
    salt: u64,
) -> Result<Vec<BuiltGraph>, DataError> {
    let mut filler = open_filler(
        cfg.filler,
        cfg.filler_path.as_deref(),
        salt,
        FakerBudget::Trace,
    )?;
    let ts = cfg.timestamp_column("timestamp");
    let prompt_col = cfg.prompt_tokens_column("input_length");
    let output_col = cfg.output_tokens_column("output_length");
    let duration_col = cfg.duration_column();
    single_turn(
        rows,
        &ts,
        &prompt_col,
        &output_col,
        &duration_col,
        |row, i, n_in| {
            let _ = (row, i);
            filler.text(tokenizer, n_in as usize, "")
        },
    )
}

pub fn mooncake(
    rows: &[Map<String, Value>],
    cfg: &MooncakeTraceArgs,
    tokenizer: &dyn Tokenizer,
    builder: &mut HashPromptBuilder,
) -> Result<Vec<BuiltGraph>, DataError> {
    let ts = cfg.trace.timestamp_column("timestamp");
    let prompt_col = cfg.trace.prompt_tokens_column("input_length");
    let output_col = cfg.trace.output_tokens_column("output_length");
    let duration_col = cfg.trace.duration_column();
    let hash_col = cfg.hash_ids_column.clone();
    single_turn(
        rows,
        &ts,
        &prompt_col,
        &output_col,
        &duration_col,
        |row, _i, n_in| {
            let ids = hash_ids(row, &hash_col)?;
            builder.prompt(tokenizer, &ids, n_in)
        },
    )
}

pub fn mooncake_builder(
    cfg: &MooncakeTraceArgs,
    salt: u64,
) -> Result<HashPromptBuilder, DataError> {
    let filler = open_filler(
        cfg.trace.filler,
        cfg.trace.filler_path.as_deref(),
        salt,
        FakerBudget::Trace,
    )?;
    Ok(HashPromptBuilder::new(
        cfg.hash_id_block_size,
        BlockTail::Remainder,
        salt,
        filler,
    ))
}

fn single_turn<F>(
    rows: &[Map<String, Value>],
    ts: &str,
    prompt_col: &str,
    output_col: &str,
    duration_col: &str,
    mut prompt_for: F,
) -> Result<Vec<BuiltGraph>, DataError>
where
    F: FnMut(&Map<String, Value>, usize, u64) -> Result<String, DataError>,
{
    let mut indexed: Vec<(f64, usize)> = rows
        .iter()
        .enumerate()
        .map(|(i, row)| Ok((num(row, ts)?, i)))
        .collect::<Result<_, DataError>>()?;
    indexed.sort_by(|a, b| a.0.total_cmp(&b.0));
    let origin = indexed.first().map(|p| p.0).unwrap_or(0.0);
    let total = indexed.len();
    let loop_started = Instant::now();
    let mut last_progress_log = loop_started;
    let mut out = Vec::new();
    for (order, (timestamp, index)) in indexed.into_iter().enumerate() {
        let row = &rows[index];
        let n_in = u64_col(row, prompt_col)?;
        let n_out = u64_col(row, output_col)?;
        let text = prompt_for(row, order, n_in)?;
        let processed = order + 1;
        if should_log_single_turn_progress(processed, total, last_progress_log, Instant::now()) {
            let elapsed_s = loop_started.elapsed().as_secs_f64();
            info!(
                processed,
                total, elapsed_s, "building single-turn trace graphs"
            );
            last_progress_log = Instant::now();
        }
        let node = format!("t{order}");
        let data = ConversationGraphData {
            graph_id: Some(format!("row-{index}")),
            turns: vec![turn(
                node,
                "default",
                Vec::new(),
                timestamp - origin,
                duration_of(row, duration_col),
                None,
            )],
        };
        let request = GenerationRequest::new(text, n_in, Some(n_out));
        out.push(BuiltGraph {
            data,
            requests: vec![request],
        });
    }
    Ok(out)
}

const SINGLE_TURN_PROGRESS_MIN_ROWS: usize = 1000;
const SINGLE_TURN_PROGRESS_ROW_INTERVAL: usize = 5000;
const WEKA_CONVERSATION_LOG_INTERVAL: usize = 25;

/// Whether to emit a progress log for the single-turn build loop.
fn should_log_single_turn_progress(
    processed: usize,
    total: usize,
    last_log: Instant,
    now: Instant,
) -> bool {
    should_log_periodic_progress(
        processed,
        total,
        last_log,
        now,
        SINGLE_TURN_PROGRESS_ROW_INTERVAL,
        SINGLE_TURN_PROGRESS_MIN_ROWS,
    )
}

fn should_log_weka_build_progress(
    conversations_done: usize,
    total_conversations: usize,
    turns_built: usize,
    total_turns: usize,
    last_log: Instant,
    now: Instant,
) -> bool {
    if total_conversations >= 50
        && conversations_done > 0
        && conversations_done.is_multiple_of(WEKA_CONVERSATION_LOG_INTERVAL)
    {
        return true;
    }
    should_log_periodic_progress(
        turns_built,
        total_turns.max(total_conversations),
        last_log,
        now,
        SINGLE_TURN_PROGRESS_ROW_INTERVAL,
        SINGLE_TURN_PROGRESS_MIN_ROWS,
    )
}

fn hash_ids(row: &Map<String, Value>, column: &str) -> Result<Vec<i64>, DataError> {
    let Some(value) = row.get(column) else {
        return Err(DataError::Message(format!(
            "missing hash id column '{column}'"
        )));
    };
    let arr = value
        .as_array()
        .ok_or_else(|| DataError::Message(format!("column '{column}' must be a list")))?;
    arr.iter()
        .map(|v| {
            v.as_i64()
                .or_else(|| v.as_u64().and_then(|n| i64::try_from(n).ok()))
                .or_else(|| {
                    v.as_f64().and_then(|n| {
                        // Reject NaN/inf and fractional values rather than
                        // silently generating a bogus zero or truncated id.
                        (n.is_finite()
                            && n.fract() == 0.0
                            && n >= i64::MIN as f64
                            && n <= i64::MAX as f64)
                            .then_some(n as i64)
                    })
                })
                .ok_or_else(|| DataError::Message("hash ids must be integers".into()))
        })
        .collect()
}

pub fn weka_builder(cfg: &WekaTraceArgs, salt: u64) -> Result<HashPromptBuilder, DataError> {
    let filler = open_filler(
        cfg.trace.filler,
        cfg.trace.filler_path.as_deref(),
        salt,
        FakerBudget::Trace,
    )?;
    Ok(HashPromptBuilder::new(
        cfg.hash_id_block_size,
        BlockTail::DropPartial,
        salt,
        filler,
    ))
}

pub fn weka(
    rows: &[Map<String, Value>],
    cfg: &WekaTraceArgs,
    tokenizer: &dyn Tokenizer,
    salt: u64,
    global_builder: &mut HashPromptBuilder,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Vec<BuiltGraph>, DataError> {
    let ts = cfg.trace.timestamp_column("t");
    let id_col = cfg
        .trace
        .conversation_id_column
        .clone()
        .unwrap_or_else(|| "id".into());
    let cols = WekaColumns {
        prompt: cfg.trace.prompt_tokens_column("in"),
        output: cfg.trace.output_tokens_column("out"),
        duration: cfg.trace.duration_column(),
        hash_ids: cfg.hash_ids_column.clone(),
    };
    let mut origin = f64::INFINITY;
    for row in rows {
        let items = weka_request_items(row);
        let times = absolute_times_items(items, &ts, 0.0, false);
        if let Some(min_t) = times.into_iter().reduce(f64::min) {
            origin = origin.min(min_t);
        }
    }
    if !origin.is_finite() {
        origin = 0.0;
    }
    let total_conversations = rows.len();
    let estimated_turns = rows.iter().map(weka_top_level_request_count).sum::<usize>();
    info!(
        conversations = total_conversations,
        estimated_turns, "building weka trace graphs"
    );
    report_load_status(
        status,
        format!("Building weka graphs (0/{total_conversations} conversations)"),
    );
    let build_started = Instant::now();
    let mut last_progress_log = build_started;
    let mut turns_built = 0usize;
    let mut out = Vec::new();
    for (conv_index, row) in rows.iter().enumerate() {
        let mut on_turn = || {};
        let Some(built) = weka_conversation(
            row,
            cfg,
            tokenizer,
            salt,
            global_builder,
            origin,
            &mut WekaBuildCtx {
                id_col: &id_col,
                ts: &ts,
                cols: &cols,
                on_turn: &mut on_turn,
            },
        )?
        else {
            continue;
        };
        turns_built += built.requests.len();
        let now = Instant::now();
        if should_log_weka_build_progress(
            conv_index + 1,
            total_conversations,
            turns_built,
            estimated_turns,
            last_progress_log,
            now,
        ) {
            let elapsed_s = build_started.elapsed().as_secs_f64();
            let conversations_done = conv_index + 1;
            info!(
                conversations_done,
                conversations = total_conversations,
                turns_built,
                estimated_turns,
                elapsed_s,
                "building weka trace graphs"
            );
            report_load_status(
                status,
                format!(
                    "Building weka graphs ({conversations_done}/{total_conversations} conv, {turns_built} turns)"
                ),
            );
            last_progress_log = now;
        }
        if !built.data.turns.is_empty() {
            out.push(built);
        }
    }
    Ok(out)
}

/// Build one WEKA conversation. `origin` is the trace-wide minimum timestamp
/// used for relative times. Returns `None` when the row has no API turns.
pub(crate) struct WekaBuildCtx<'a> {
    pub(crate) id_col: &'a str,
    pub(crate) ts: &'a str,
    pub(crate) cols: &'a WekaColumns,
    pub(crate) on_turn: &'a mut dyn FnMut(),
}

pub(crate) fn weka_conversation(
    row: &Map<String, Value>,
    cfg: &WekaTraceArgs,
    tokenizer: &dyn Tokenizer,
    salt: u64,
    global_builder: &mut HashPromptBuilder,
    origin: f64,
    ctx: &mut WekaBuildCtx<'_>,
) -> Result<Option<BuiltGraph>, DataError> {
    let conv_id = row
        .get(ctx.id_col)
        .map(|v| v.to_string())
        .unwrap_or_else(|| "conv".into());
    let mut local_builder = global_builder.duplicate_tables();
    let builder: &mut HashPromptBuilder = match cfg.hash_id_scope {
        HashIdScope::Local => &mut local_builder,
        HashIdScope::Global => global_builder,
    };
    let _ = salt;
    let mut spawn_seq = 0u32;
    let (specs, _) = emit_chain(
        weka_request_items(row),
        &ChainCtx {
            agent_id: "main",
            node_prefix: "main",
            preceding_parent_id: None,
            first_turn_history: HistoryContext::New,
            spawn: 0.0,
            relative: false,
            conversation_id: &conv_id,
            ts: ctx.ts,
        },
        ctx.cols,
        &mut spawn_seq,
    )?;
    if specs.is_empty() {
        return Ok(None);
    }
    let built = specs_to_graph(
        &conv_id,
        &specs,
        cfg,
        tokenizer,
        builder,
        origin,
        ctx.on_turn,
    )?;
    if built.data.turns.is_empty() {
        Ok(None)
    } else {
        Ok(Some(built))
    }
}

/// Minimum absolute timestamp on one WEKA row, if any request carries one.
pub(crate) fn weka_row_origin(row: &Map<String, Value>, ts: &str) -> Option<f64> {
    let times = absolute_times_items(weka_request_items(row), ts, 0.0, false);
    times.into_iter().reduce(f64::min)
}

pub(crate) struct WekaColumns {
    pub(crate) prompt: String,
    pub(crate) output: String,
    pub(crate) duration: String,
    pub(crate) hash_ids: String,
}

enum WekaRequestItems<'a> {
    Array(&'a [Value]),
    Single(&'a Map<String, Value>),
}

fn weka_request_items(row: &Map<String, Value>) -> WekaRequestItems<'_> {
    if let Some(list) = row.get("requests").and_then(Value::as_array) {
        WekaRequestItems::Array(list)
    } else {
        WekaRequestItems::Single(row)
    }
}

fn weka_top_level_request_count(row: &Map<String, Value>) -> usize {
    match weka_request_items(row) {
        WekaRequestItems::Array(list) => list.len(),
        WekaRequestItems::Single(_) => 1,
    }
}

fn absolute_times_items(
    items: WekaRequestItems<'_>,
    ts: &str,
    spawn: f64,
    relative: bool,
) -> Vec<f64> {
    if let WekaRequestItems::Single(row) = items {
        // Reuse `optional_num` so numeric strings are accepted here too; the
        // chain path already does, and mixing the two shifted relative times.
        if let Some(raw) = optional_num(row, ts) {
            return vec![if relative { spawn + raw } else { raw }];
        }
        return Vec::new();
    }
    let WekaRequestItems::Array(values) = items else {
        return Vec::new();
    };
    let mut times = Vec::new();
    for item in values {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if obj.get("type").and_then(Value::as_str) == Some("subagent") {
            let inner = obj.get("requests").and_then(Value::as_array);
            if let Some(inner) = inner {
                if let Some(first) = inner.first().and_then(Value::as_object) {
                    let child_spawn = optional_num(obj, ts).unwrap_or(0.0);
                    let mapped_spawn = if relative {
                        spawn + child_spawn
                    } else {
                        child_spawn
                    };
                    let first_t = optional_num(first, ts).unwrap_or(child_spawn);
                    let child_relative = first_t < child_spawn;
                    times.extend(absolute_times_items(
                        WekaRequestItems::Array(inner),
                        ts,
                        mapped_spawn,
                        child_relative,
                    ));
                }
            }
            continue;
        }
        if let Some(raw) = optional_num(obj, ts) {
            times.push(if relative { spawn + raw } else { raw });
        }
    }
    times
}

struct TurnSpec {
    node_id: String,
    agent_id: String,
    parents: Vec<ConversationParentRef>,
    prompt_tokens: u64,
    output_tokens: u64,
    trace_duration: Option<f64>,
    think_time: Option<f64>,
    hash_ids: Vec<i64>,
    absolute_t: f64,
    turn_type: TurnType,
    include_tools: bool,
    include_response: bool,
}

struct ChainCtx<'a> {
    agent_id: &'a str,
    node_prefix: &'a str,
    preceding_parent_id: Option<&'a str>,
    first_turn_history: HistoryContext,
    spawn: f64,
    relative: bool,
    conversation_id: &'a str,
    ts: &'a str,
}

fn emit_chain(
    items: WekaRequestItems<'_>,
    ctx: &ChainCtx<'_>,
    cols: &WekaColumns,
    spawn_seq: &mut u32,
) -> Result<(Vec<TurnSpec>, Option<String>), DataError> {
    match items {
        WekaRequestItems::Array(list) => emit_chain_values(list, ctx, cols, spawn_seq),
        WekaRequestItems::Single(row) => {
            let one = Value::Object(row.clone());
            emit_chain_values(std::slice::from_ref(&one), ctx, cols, spawn_seq)
        }
    }
}

/// Flatten one WEKA request/subagent chain into turn specs.
///
/// Subagent entries recurse with their own relative timestamps and contribute
/// their specs to the same chain. `pending_join` tracks child chains that have
/// not yet returned a terminal node so the next turn can wait on all of them.
/// Returns the specs plus the last node id, which the caller uses as the parent
/// of the next sibling chain.
fn emit_chain_values(
    request_values: &[Value],
    ctx: &ChainCtx<'_>,
    cols: &WekaColumns,
    spawn_seq: &mut u32,
) -> Result<(Vec<TurnSpec>, Option<String>), DataError> {
    let mut specs = Vec::new();
    let mut pending_join: Vec<String> = Vec::new();
    let mut last_chain_id: Option<String> = None;
    let mut chain_idx = 0u32;
    let mut prev_stop: Option<String> = None;
    for item in request_values {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if obj.get("type").and_then(Value::as_str) == Some("subagent") {
            let inner = obj.get("requests").and_then(Value::as_array);
            let Some(inner) = inner else {
                continue;
            };
            if inner.is_empty() {
                continue;
            }
            let spawn_id = *spawn_seq;
            *spawn_seq += 1;
            let child_agent = obj
                .get("agent_id")
                .and_then(Value::as_str)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("sa_{spawn_id}"));
            if last_chain_id.is_none() {
                warn!(
                    conversation = ctx.conversation_id,
                    agent = %child_agent,
                    "WEKA subagent has no preceding parent turn; replaying as an independent root"
                );
            }
            let spawn_t = optional_num(obj, ctx.ts).ok_or_else(|| {
                DataError::Message(format!(
                    "WEKA conversation '{}' is missing timestamp column '{}'",
                    ctx.conversation_id, ctx.ts
                ))
            })?;
            let mapped_spawn = if ctx.relative {
                ctx.spawn + spawn_t
            } else {
                spawn_t
            };
            let first_inner = inner
                .first()
                .and_then(Value::as_object)
                .and_then(|r| optional_num(r, ctx.ts))
                .unwrap_or(spawn_t);
            let child_prefix = format!("sa_{spawn_id}");
            let (child_specs, child_last) = emit_chain(
                WekaRequestItems::Array(inner),
                &ChainCtx {
                    agent_id: &child_agent,
                    node_prefix: &child_prefix,
                    preceding_parent_id: last_chain_id.as_deref(),
                    first_turn_history: HistoryContext::New,
                    spawn: mapped_spawn,
                    relative: first_inner < spawn_t,
                    conversation_id: ctx.conversation_id,
                    ts: ctx.ts,
                },
                cols,
                spawn_seq,
            )?;
            specs.extend(child_specs);
            if let Some(last) = child_last {
                pending_join.push(last);
            }
            continue;
        }
        let mut parents = Vec::new();
        if let Some(last) = &last_chain_id {
            parents.push(ConversationParentRef {
                parent_node_id: last.clone(),
                history_context: HistoryContext::Full,
            });
        } else if let Some(preceding) = ctx.preceding_parent_id {
            parents.push(ConversationParentRef {
                parent_node_id: preceding.to_string(),
                history_context: ctx.first_turn_history,
            });
        }
        for join_id in pending_join.drain(..) {
            parents.push(ConversationParentRef {
                parent_node_id: join_id,
                history_context: HistoryContext::Last,
            });
        }
        let raw_t = optional_num(obj, ctx.ts).ok_or_else(|| {
            DataError::Message(format!(
                "WEKA conversation '{}' is missing timestamp column '{}'",
                ctx.conversation_id, ctx.ts
            ))
        })?;
        let node_id = format!("{}_{chain_idx}", ctx.node_prefix);
        let class = classify_weka(obj, prev_stop.as_deref());
        specs.push(TurnSpec {
            node_id: node_id.clone(),
            agent_id: ctx.agent_id.to_string(),
            parents,
            prompt_tokens: u64_col(obj, &cols.prompt)?,
            output_tokens: u64_col(obj, &cols.output)?,
            trace_duration: weka_duration(obj, &cols.duration),
            think_time: optional_num(obj, "think_time"),
            hash_ids: hash_ids(obj, &cols.hash_ids)?,
            absolute_t: if ctx.relative {
                ctx.spawn + raw_t
            } else {
                raw_t
            },
            turn_type: class.turn_type,
            include_tools: class.include_tools,
            include_response: class.include_response,
        });
        last_chain_id = Some(node_id);
        chain_idx += 1;
        prev_stop = obj
            .get("stop")
            .and_then(Value::as_str)
            .map(|s| s.to_string());
    }
    Ok((specs, last_chain_id))
}

struct WekaToolClass {
    turn_type: TurnType,
    include_tools: bool,
    include_response: bool,
}

fn classify_weka(row: &Map<String, Value>, prev_stop: Option<&str>) -> WekaToolClass {
    let input_types: Vec<String> = row
        .get("input_types")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let stop = row.get("stop").and_then(Value::as_str).unwrap_or("");
    let is_tool_call = stop == "tool_use";
    let mut is_tool_result = input_types.iter().any(|t| t == "tool_result");
    if !is_tool_result && input_types.is_empty() && prev_stop == Some("tool_use") {
        is_tool_result = true;
    }
    if is_tool_result {
        // A row that both consumes a tool result and stops on tool_use stays
        // in the tool loop, so the next completion still receives tools.
        WekaToolClass {
            turn_type: TurnType::ToolResponseInjection,
            include_tools: is_tool_call,
            include_response: true,
        }
    } else if is_tool_call {
        WekaToolClass {
            turn_type: TurnType::ClientToolCall,
            include_tools: true,
            include_response: false,
        }
    } else {
        WekaToolClass {
            turn_type: TurnType::Standard,
            include_tools: false,
            include_response: false,
        }
    }
}

/// Turns that fit in `max_len` cumulative input+output tokens.
///
/// The first turn that would exceed the budget, and every turn after it, is
/// dropped. An empty slice means the first turn already does not fit.
fn retained_specs(specs: &[TurnSpec], max_len: Option<u64>) -> &[TurnSpec] {
    let Some(max_len) = max_len else {
        return specs;
    };
    let mut running = 0u64;
    for (index, spec) in specs.iter().enumerate() {
        let added = spec.prompt_tokens.saturating_add(spec.output_tokens);
        if running.saturating_add(added) > max_len {
            if index == 0 {
                return &[];
            }
            return &specs[..index];
        }
        running = running.saturating_add(added);
    }
    specs
}

/// Timing-only WEKA graph: timestamps and durations, no prompt text.
pub(crate) fn weka_timing_data(
    row: &Map<String, Value>,
    cfg: &WekaTraceArgs,
    origin: f64,
    id_col: &str,
    ts: &str,
    cols: &WekaColumns,
) -> Result<Option<ConversationGraphData>, DataError> {
    let conv_id = row
        .get(id_col)
        .map(|v| v.to_string())
        .unwrap_or_else(|| "conv".into());
    let mut spawn_seq = 0u32;
    let (specs, _) = emit_chain(
        weka_request_items(row),
        &ChainCtx {
            agent_id: "main",
            node_prefix: "main",
            preceding_parent_id: None,
            first_turn_history: HistoryContext::New,
            spawn: 0.0,
            relative: false,
            conversation_id: &conv_id,
            ts,
        },
        cols,
        &mut spawn_seq,
    )?;
    let kept = retained_specs(&specs, cfg.max_context_len);
    if kept.is_empty() {
        return Ok(None);
    }
    let turns = kept
        .iter()
        .map(|spec| {
            turn(
                spec.node_id.clone(),
                spec.agent_id.clone(),
                spec.parents.clone(),
                spec.absolute_t - origin,
                spec.trace_duration,
                spec.think_time,
            )
        })
        .collect();
    Ok(Some(ConversationGraphData {
        graph_id: Some(conv_id),
        turns,
    }))
}

fn specs_to_graph(
    conv_id: &str,
    specs: &[TurnSpec],
    cfg: &WekaTraceArgs,
    tokenizer: &dyn Tokenizer,
    builder: &mut HashPromptBuilder,
    origin: f64,
    on_turn: &mut dyn FnMut(),
) -> Result<BuiltGraph, DataError> {
    let specs = retained_specs(specs, cfg.max_context_len);
    let mut turns = Vec::new();
    let mut requests = Vec::new();
    let mut tool_sampler = cfg.tool_response_tokens.map(|avg| {
        IntegerRangeSampler::new(
            avg,
            cfg.tool_response_tokens_stdev,
            cfg.tool_response_tokens_min,
            cfg.tool_response_tokens_max,
            origin.to_bits().max(1),
        )
    });
    for spec in specs {
        let n_in = spec.prompt_tokens;
        let n_out = spec.output_tokens;
        let text = builder.prompt(tokenizer, &spec.hash_ids, n_in)?;
        let output_tokens = if spec.turn_type == TurnType::ClientToolCall {
            None
        } else {
            Some(n_out)
        };
        let mut request = GenerationRequest::new(text, n_in, output_tokens);
        request.turn_type = spec.turn_type;
        if spec.include_tools {
            request.tools = Some(crate::synthetic::resolve_tool_defs(cfg.tools.as_ref()));
            request.tool_choice = Some("required".into());
        }
        if spec.include_response {
            request.tool_responses = vec![crate::synthetic::tool_response_from_builder(
                tokenizer,
                tool_sampler.as_mut(),
                builder,
            )?];
            if spec.turn_type == TurnType::ToolResponseInjection {
                request.text = None;
            }
        }
        on_turn();
        turns.push(turn(
            spec.node_id.clone(),
            spec.agent_id.clone(),
            spec.parents.clone(),
            spec.absolute_t - origin,
            spec.trace_duration,
            spec.think_time,
        ));
        requests.push(request);
    }
    Ok(BuiltGraph {
        data: ConversationGraphData {
            graph_id: Some(conv_id.to_string()),
            turns,
        },
        requests,
    })
}

const NON_LLM: &[&str] = &["invoke_agent", "execute_tool", "embeddings"];
const LLM_OPS: &[&str] = &["chat", "generate", "text_completion"];

/// Convert OTEL span rows into conversation graphs.
///
/// Spans are grouped into conversations, filtered to LLM operations, and
/// ordered by timestamp. Tool-call and tool-result spans are paired into
/// synthetic injection turns so a replayed conversation includes the tool round
/// trip. Relative timestamps are anchored on the earliest LLM span per group.
pub fn otel(
    rows: &[Map<String, Value>],
    cfg: &OtelTraceArgs,
) -> Result<Vec<BuiltGraph>, DataError> {
    let groups = group_spans(rows, cfg);
    let mut out = Vec::new();
    for (index, spans) in groups.into_iter().enumerate() {
        let llm: Vec<&Map<String, Value>> = spans.iter().filter(|s| is_llm_span(s, cfg)).collect();
        if llm.is_empty() {
            continue;
        }
        let mut turns = Vec::new();
        let mut requests = Vec::new();
        let origin = llm
            .iter()
            .filter_map(|s| span_time(s, &cfg.span_timestamp_field))
            .reduce(f64::min)
            .unwrap_or(0.0);
        let mut prev_messages: Vec<Value> = Vec::new();
        let mut prev_id: Option<String> = None;
        let mut cursor = 0usize;
        let mut node_i = 0usize;
        while cursor < llm.len() {
            let span = llm[cursor];
            let attrs = span_attributes(span);
            let input = parse_messages(attrs.get("gen_ai.input.messages"));
            let (messages, history) = match cfg.history {
                OtelHistory::Trace => (input.clone(), HistoryContext::New),
                OtelHistory::Runtime => {
                    let delta = message_delta(&prev_messages, &input);
                    (delta, HistoryContext::Full)
                }
            };
            let n_in = usage_tokens(&attrs, &cfg.input_tokens_attributes).unwrap_or(0);
            let n_out = usage_tokens(&attrs, &cfg.output_tokens_attributes).unwrap_or(0);
            let node_id = format!("otel_{index}_{node_i}");
            node_i += 1;
            let mut parents = Vec::new();
            if let Some(prev) = &prev_id {
                parents.push(ConversationParentRef {
                    parent_node_id: prev.clone(),
                    history_context: history,
                });
            }
            let ts = span_time(span, &cfg.span_timestamp_field).unwrap_or(origin) - origin;
            let toolish = is_tool_call_span(&attrs);
            let mut request = GenerationRequest::new(
                messages
                    .last()
                    .and_then(|m| m.get("content"))
                    .map(|c| c.to_string())
                    .unwrap_or_default(),
                n_in,
                if toolish { None } else { Some(n_out) },
            );
            if !messages.is_empty() {
                request.messages = Some(messages.clone());
                request.text = None;
            }
            if toolish {
                request.turn_type = TurnType::ClientToolCall;
                request.tools = Some(tools_for_span(&attrs)?);
                request.tool_choice = Some(cfg.tool_choice.clone());
            }
            turns.push(turn(
                node_id.clone(),
                "default",
                parents,
                ts,
                span_duration(span),
                None,
            ));
            requests.push(request);
            prev_messages = input;
            if !toolish {
                prev_id = Some(node_id);
                cursor += 1;
                continue;
            }
            let mut call_cursor = cursor;
            loop {
                let next = call_cursor + 1;
                if next < llm.len() {
                    if let Some(responses) = tool_result_delta(llm[call_cursor], llm[next]) {
                        let next_span = llm[next];
                        let next_attrs = span_attributes(next_span);
                        let chained = is_tool_call_span(&next_attrs);
                        let next_out =
                            usage_tokens(&next_attrs, &cfg.output_tokens_attributes).unwrap_or(0);
                        let mut inject = GenerationRequest::new(
                            "",
                            0,
                            if chained { None } else { Some(next_out) },
                        );
                        inject.turn_type = TurnType::ToolResponseInjection;
                        inject.text = None;
                        inject.tool_responses = responses;
                        if chained {
                            inject.tools = Some(tools_for_span(&next_attrs)?);
                            inject.tool_choice = Some(cfg.tool_choice.clone());
                        }
                        let inject_id = format!("otel_{index}_{node_i}");
                        node_i += 1;
                        let inject_ts = span_time(next_span, &cfg.span_timestamp_field)
                            .unwrap_or(origin)
                            - origin;
                        let parent = turns
                            .last()
                            .map(|node| node.node_id.clone())
                            .unwrap_or_else(|| node_id.clone());
                        turns.push(turn(
                            inject_id.clone(),
                            "default",
                            vec![ConversationParentRef {
                                parent_node_id: parent,
                                history_context: HistoryContext::Full,
                            }],
                            inject_ts,
                            span_duration(next_span),
                            None,
                        ));
                        requests.push(inject);
                        prev_id = Some(inject_id);
                        prev_messages = parse_messages(next_attrs.get("gen_ai.input.messages"));
                        call_cursor = next;
                        if chained {
                            continue;
                        }
                        cursor = call_cursor + 1;
                        break;
                    }
                }
                let (responses, inject_ts) =
                    placeholder_tool_results(&spans, llm[call_cursor], cfg, origin);
                let mut inject = GenerationRequest::new("", 0, None);
                inject.turn_type = TurnType::ToolResponseInjection;
                inject.text = None;
                inject.tool_responses = responses;
                let inject_id = format!("otel_{index}_{node_i}");
                node_i += 1;
                let parent = turns.last().map(|t| t.node_id.clone()).unwrap_or(node_id);
                turns.push(turn(
                    inject_id.clone(),
                    "default",
                    vec![ConversationParentRef {
                        parent_node_id: parent,
                        history_context: HistoryContext::Full,
                    }],
                    inject_ts,
                    Some(0.0),
                    None,
                ));
                requests.push(inject);
                prev_id = Some(inject_id);
                cursor = call_cursor + 1;
                break;
            }
        }
        out.push(BuiltGraph {
            data: ConversationGraphData {
                graph_id: Some(format!("otel-{index}")),
                turns,
            },
            requests,
        });
    }
    Ok(out)
}

fn group_spans(rows: &[Map<String, Value>], cfg: &OtelTraceArgs) -> Vec<Vec<Map<String, Value>>> {
    let mut groups = Vec::new();
    let mut current_id: Option<String> = None;
    let mut current: Vec<Map<String, Value>> = Vec::new();
    for row in rows {
        if let Some(spans) = row.get(&cfg.spans_column).and_then(Value::as_array) {
            if !current.is_empty() {
                groups.push(std::mem::take(&mut current));
                current_id = None;
            }
            let group = spans.iter().filter_map(Value::as_object).cloned().collect();
            groups.push(group);
            continue;
        }
        let id = row
            .get(&cfg.trace_id_column)
            .map(|v| v.to_string())
            .unwrap_or_default();
        if current_id.as_ref() != Some(&id) {
            if !current.is_empty() {
                groups.push(std::mem::take(&mut current));
            }
            current_id = Some(id);
        }
        current.push(row.clone());
    }
    if !current.is_empty() {
        groups.push(current);
    }
    groups
}

fn is_llm_span(span: &Map<String, Value>, cfg: &OtelTraceArgs) -> bool {
    if span
        .get("status")
        .and_then(Value::as_object)
        .and_then(|s| s.get("code"))
        .and_then(Value::as_i64)
        == Some(2)
    {
        return false;
    }
    let attrs = span_attributes(span);
    let op = attrs
        .get("gen_ai.operation.name")
        .and_then(Value::as_str)
        .unwrap_or("");
    if NON_LLM.contains(&op) {
        return false;
    }
    if LLM_OPS.contains(&op) {
        return true;
    }
    usage_tokens(&attrs, &cfg.input_tokens_attributes).is_some()
        || usage_tokens(&attrs, &cfg.output_tokens_attributes).is_some()
}

fn span_attributes(span: &Map<String, Value>) -> Map<String, Value> {
    span.get("attributes")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

fn span_time(span: &Map<String, Value>, field: &str) -> Option<f64> {
    let attrs = span_attributes(span);
    let raw = span.get(field).or_else(|| attrs.get(field));
    match raw {
        Some(Value::Number(n)) => n.as_f64().map(normalize_epoch),
        Some(Value::String(s)) => parse_time_string(s),
        _ => None,
    }
}

fn normalize_epoch(value: f64) -> f64 {
    if value > 1e14 {
        value / 1e9
    } else if value > 1e11 {
        value / 1e3
    } else {
        value
    }
}

fn parse_time_string(value: &str) -> Option<f64> {
    if let Ok(n) = value.parse::<f64>() {
        return Some(normalize_epoch(n));
    }
    // ISO-8601 without extra deps: accept `YYYY-MM-DDTHH:MM:SS` as unix via a small parser.
    chrono_lite(value)
}

fn chrono_lite(value: &str) -> Option<f64> {
    let value = value.trim().trim_end_matches('Z');
    let (date, time) = value.split_once('T').or_else(|| value.split_once(' '))?;
    let mut d = date.split('-');
    let year: i32 = d.next()?.parse().ok()?;
    let month: u32 = d.next()?.parse().ok()?;
    let day: u32 = d.next()?.parse().ok()?;
    let mut t = time.split(':');
    let hour: u32 = t.next()?.parse().ok()?;
    let min: u32 = t.next()?.parse().ok()?;
    let sec: f64 = t.next().unwrap_or("0").parse().ok()?;
    // Validate ranges before `days_from_civil`: a zero day would underflow
    // `day - 1`, and bogus months/days silently produce a wrong epoch.
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || min > 59
        || !sec.is_finite()
        || !(0.0..60.0).contains(&sec)
    {
        return None;
    }
    Some(
        days_from_civil(year, month, day) as f64 * 86400.0
            + hour as f64 * 3600.0
            + min as f64 * 60.0
            + sec,
    )
}

/// Days since 1970-01-01 for a proleptic Gregorian date.
///
/// Callers must pass a validated `month`/`day`; `day - 1` is unsigned.
fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year } as i64;
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp as u64 + 2) / 5 + day as u64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146097 + doe as i64) - 719468
}

fn span_duration(span: &Map<String, Value>) -> Option<f64> {
    let start = span
        .get("start_time")
        .and_then(Value::as_f64)
        .map(normalize_epoch);
    let end = span
        .get("end_time")
        .and_then(Value::as_f64)
        .map(normalize_epoch);
    match (start, end) {
        (Some(s), Some(e)) if e >= s => Some(e - s),
        _ => None,
    }
}

fn usage_tokens(attrs: &Map<String, Value>, keys: &[String]) -> Option<u64> {
    for key in keys {
        if let Some(n) = attrs.get(key).and_then(Value::as_u64) {
            return Some(n);
        }
        if let Some(n) = attrs.get(key).and_then(Value::as_f64) {
            return Some(n as u64);
        }
    }
    None
}

fn parse_messages(value: Option<&Value>) -> Vec<Value> {
    let Some(value) = value else {
        return Vec::new();
    };
    let parsed = if let Some(s) = value.as_str() {
        serde_json::from_str::<Value>(s).unwrap_or(Value::Null)
    } else {
        value.clone()
    };
    parsed.as_array().cloned().unwrap_or_default()
}

fn message_delta(prev: &[Value], curr: &[Value]) -> Vec<Value> {
    if curr.starts_with(prev) {
        curr[prev.len()..].to_vec()
    } else {
        curr.to_vec()
    }
}

fn messages_have_tool_calls(messages: &[Value]) -> bool {
    messages.iter().any(|m| {
        m.get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
    })
}

fn is_tool_call_span(attrs: &Map<String, Value>) -> bool {
    // Output messages, not the input transcript. Prior tool calls in history
    // must not mark the next text turn as a tool request.
    messages_have_tool_calls(&span_output_messages(attrs)) || finish_is_tool(attrs)
}

fn span_output_messages(attrs: &Map<String, Value>) -> Vec<Value> {
    let messages = parse_messages(attrs.get("gen_ai.output.messages"));
    if !messages.is_empty() {
        return messages;
    }
    match attrs.get("gen_ai.output.text").and_then(Value::as_str) {
        Some(text) if !text.is_empty() => {
            vec![serde_json::json!({"role": "assistant", "content": text})]
        }
        _ => Vec::new(),
    }
}

fn tools_for_span(attrs: &Map<String, Value>) -> Result<Vec<Value>, DataError> {
    let Some(raw) = attrs.get("gen_ai.tool.definitions") else {
        return Ok(guidellm_schemas::default_synthetic_tools());
    };
    if raw.as_str() == Some("") || raw.is_null() {
        return Ok(guidellm_schemas::default_synthetic_tools());
    }
    let parsed = if let Some(text) = raw.as_str() {
        serde_json::from_str::<Value>(text).map_err(|_| {
            DataError::Message("OTEL format: gen_ai.tool.definitions is not valid JSON".into())
        })?
    } else {
        raw.clone()
    };
    if parsed.is_null() {
        return Ok(guidellm_schemas::default_synthetic_tools());
    }
    parsed.as_array().cloned().ok_or_else(|| {
        DataError::Message("OTEL format: gen_ai.tool.definitions must be a list".into())
    })
}

fn tool_result_delta(prev: &Map<String, Value>, curr: &Map<String, Value>) -> Option<Vec<String>> {
    let prev_attrs = span_attributes(prev);
    let curr_attrs = span_attributes(curr);
    let prev_input = parse_messages(prev_attrs.get("gen_ai.input.messages"));
    let prev_output = span_output_messages(&prev_attrs);
    let curr_input = parse_messages(curr_attrs.get("gen_ai.input.messages"));
    if prev_input.is_empty() || prev_output.is_empty() || curr_input.is_empty() {
        return None;
    }
    let prefix_len = prev_input.len() + prev_output.len();
    if curr_input.len() < prefix_len {
        return None;
    }
    if curr_input[..prev_input.len()] != prev_input[..] {
        return None;
    }
    if curr_input[prev_input.len()..prefix_len] != prev_output[..] {
        return None;
    }
    let delta = &curr_input[prefix_len..];
    if delta.is_empty()
        || delta
            .iter()
            .any(|m| m.get("role").and_then(Value::as_str) != Some("tool"))
    {
        return None;
    }
    Some(
        delta
            .iter()
            .map(|message| stringify_tool_result(message.get("content")))
            .collect(),
    )
}

fn stringify_tool_result(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn placeholder_tool_results(
    spans: &[Map<String, Value>],
    call: &Map<String, Value>,
    cfg: &OtelTraceArgs,
    origin: f64,
) -> (Vec<String>, f64) {
    let call_ts = span_time(call, &cfg.span_timestamp_field).unwrap_or(origin);
    let matched = execute_tool_spans_for_call(spans, call, call_ts, cfg);
    let mut results = Vec::new();
    let mut earliest: Option<f64> = None;
    for (timestamp, span) in matched {
        let Some(text) = execute_tool_result_text(span) else {
            continue;
        };
        results.push(text);
        earliest = Some(earliest.map(|t| t.min(timestamp)).unwrap_or(timestamp));
    }
    if !results.is_empty() {
        let ts = earliest.unwrap_or(call_ts) - origin;
        return (results, ts);
    }
    (
        vec![guidellm_schemas::DEFAULT_SYNTHETIC_TOOL_RESPONSE.to_string()],
        call_ts - origin,
    )
}

fn execute_tool_result_text(span: &Map<String, Value>) -> Option<String> {
    let attrs = span_attributes(span);
    let result = attrs.get("gen_ai.tool.call.result")?;
    if result.as_str() == Some("") || result.is_null() {
        return None;
    }
    Some(stringify_tool_result(Some(result)))
}

fn execute_tool_spans_for_call<'a>(
    spans: &'a [Map<String, Value>],
    llm_span: &Map<String, Value>,
    llm_start: f64,
    cfg: &OtelTraceArgs,
) -> Vec<(f64, &'a Map<String, Value>)> {
    let timed: Vec<(f64, &Map<String, Value>)> = spans
        .iter()
        .filter(|span| {
            span_attributes(span)
                .get("gen_ai.operation.name")
                .and_then(Value::as_str)
                == Some("execute_tool")
        })
        .filter_map(|span| {
            span_time(span, &cfg.span_timestamp_field).map(|timestamp| (timestamp, span))
        })
        .collect();
    let parent_of = span_parent_map(spans);
    if let Some(llm_id) = span_id(llm_span) {
        let mut descendants: Vec<_> = timed
            .iter()
            .filter(|(_, span)| is_descendant(span, &llm_id, &parent_of))
            .copied()
            .collect();
        descendants.sort_by(|a, b| a.0.total_cmp(&b.0));
        if !descendants.is_empty() {
            return descendants;
        }
    }
    let Some(llm_parent) = span_parent_id(llm_span) else {
        return Vec::new();
    };
    let end_ts = spans
        .iter()
        .filter(|span| is_llm_span(span, cfg) && span_parent_id(span) == Some(llm_parent.clone()))
        .filter_map(|span| span_time(span, &cfg.span_timestamp_field))
        .filter(|timestamp| *timestamp > llm_start)
        .reduce(f64::min)
        .unwrap_or(f64::INFINITY);
    let mut siblings: Vec<_> = timed
        .into_iter()
        .filter(|(timestamp, span)| {
            span_parent_id(span) == Some(llm_parent.clone())
                && llm_start < *timestamp
                && *timestamp < end_ts
        })
        .collect();
    siblings.sort_by(|a, b| a.0.total_cmp(&b.0));
    siblings
}

fn span_id(span: &Map<String, Value>) -> Option<String> {
    span.get("span_id")
        .and_then(|value| {
            value
                .as_str()
                .map(str::to_string)
                .or_else(|| Some(value.to_string()))
        })
        .filter(|value| !value.is_empty() && value != "null")
}

fn span_parent_id(span: &Map<String, Value>) -> Option<String> {
    span.get("parent_span_id")
        .filter(|value| !value.is_null())
        .and_then(|value| {
            value
                .as_str()
                .map(str::to_string)
                .or_else(|| Some(value.to_string()))
        })
        .filter(|value| !value.is_empty() && value != "null")
}

fn span_parent_map(spans: &[Map<String, Value>]) -> std::collections::HashMap<String, String> {
    let mut mapping = std::collections::HashMap::new();
    for span in spans {
        if let (Some(id), Some(parent)) = (span_id(span), span_parent_id(span)) {
            mapping.insert(id, parent);
        }
    }
    mapping
}

fn is_descendant(
    span: &Map<String, Value>,
    ancestor_id: &str,
    parent_of: &std::collections::HashMap<String, String>,
) -> bool {
    let mut current = span_parent_id(span);
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = current {
        if id == ancestor_id {
            return true;
        }
        if !seen.insert(id.clone()) {
            return false;
        }
        current = parent_of.get(&id).cloned();
    }
    false
}

fn finish_is_tool(attrs: &Map<String, Value>) -> bool {
    let raw = attrs.get("gen_ai.response.finish_reasons");
    let parsed = match raw {
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or(Value::Null),
        Some(other) => other.clone(),
        None => return false,
    };
    parsed.as_array().is_some_and(|items| {
        items.iter().any(|item| {
            matches!(
                item.as_str(),
                Some("tool_calls" | "tool_call" | "tool_use" | "function_call")
            )
        })
    })
}

#[cfg(test)]
mod single_turn_progress_tests {
    use std::time::Duration;

    use super::*;

    /// ## WRITTEN BY AI ##
    #[test]
    fn progress_logging_time_based_even_for_small_traces() {
        let t0 = Instant::now();
        let later = t0 + Duration::from_secs(5);
        assert!(should_log_single_turn_progress(1, 100, t0, later));
    }

    /// ## WRITTEN BY AI ##
    #[test]
    fn progress_logging_on_row_interval() {
        let t0 = Instant::now();
        assert!(should_log_single_turn_progress(5000, 10_000, t0, t0));
        assert!(!should_log_single_turn_progress(4999, 10_000, t0, t0));
    }

    /// ## WRITTEN BY AI ##
    #[test]
    fn progress_logging_on_time_interval() {
        let t0 = Instant::now();
        let later = t0 + Duration::from_secs(5);
        assert!(should_log_single_turn_progress(1, 10_000, t0, later));
    }

    /// Invalid ISO-8601 fields are rejected instead of underflowing or
    /// silently producing a wrong epoch.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn timestamp_parser_rejects_invalid_fields() {
        assert!(chrono_lite("2024-13-01T00:00:00").is_none());
        assert!(chrono_lite("2024-00-10T00:00:00").is_none());
        assert!(chrono_lite("2024-01-00T00:00:00").is_none());
        assert!(chrono_lite("2024-01-01T24:00:00").is_none());
        assert!(chrono_lite("2024-01-01T00:60:00").is_none());
        assert!(chrono_lite("2024-01-01T00:00:00").is_some());
    }

    /// Token-count and hash-id columns reject NaN and fractional values.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn numeric_columns_reject_non_integral_values() {
        let mut row = Map::new();
        row.insert("n".into(), Value::String("NaN".into()));
        assert!(u64_col(&row, "n").is_err());
        row.insert("n".into(), Value::from(1.5));
        assert!(u64_col(&row, "n").is_err());
        row.insert("n".into(), Value::from(3));
        assert_eq!(u64_col(&row, "n").unwrap(), 3);

        row.insert("ids".into(), serde_json::json!([1.5]));
        assert!(hash_ids(&row, "ids").is_err());
        row.insert("ids".into(), serde_json::json!([1, 2]));
        assert_eq!(hash_ids(&row, "ids").unwrap(), vec![1, 2]);
    }
}
