//! Load a trace `--data` value into runtime conversation graphs.

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use guidellm_config::{DataArgs, TraceDataArgs};
use guidellm_schemas::{ConversationGraph, ConversationTurnData, GenerationRequest};
use guidellm_tokenizer::{fetch_hub_file, Tokenizer, TracingDownloadProgress};
use hf_hub::Cache;
use serde_json::{Map, Value};
use tracing::{info, warn};

use crate::load_progress::{report_load_status, LoadStatus};
use crate::trace::formats::{self, BuiltGraph};
use crate::trace::session::{
    calculate_requeue_delays, graph_max_timestamp, graph_min_timestamp, shift_graph_timestamps,
    SessionTiming,
};
use crate::DataError;

/// Load raw trace rows from the dataset's configured source (HF, JSON, Parquet).
///
/// Matches Python `DatasetDeserializerFactory.deserialize` for trace formats: the
/// Hugging Face snapshot or file parse only, before graph building.
pub async fn load_trace_raw_rows(
    data: &DataArgs,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Vec<Map<String, Value>>, DataError> {
    load_trace_raw_rows_with_limit(data, None, status).await
}

/// Like [`load_trace_raw_rows`], but stop after `max_conversations` rows when set.
///
/// Used by load-timing tools so JSONL parsing and graph build stay bounded.
pub async fn load_trace_raw_rows_with_limit(
    data: &DataArgs,
    max_conversations: Option<usize>,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Vec<Map<String, Value>>, DataError> {
    let (data_kind, source) = trace_source(data)?;
    load_trace_source_rows(data_kind, &source, max_conversations, status).await
}

/// Build conversation graphs from rows already loaded via [`load_trace_raw_rows`].
///
/// Matches draining Python's trace `IterableDataset` (graph build + prompt decode).
pub fn build_trace_graphs_from_rows(
    data: &DataArgs,
    rows: &[Map<String, Value>],
    tokenizer: &dyn Tokenizer,
    seed: u64,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Vec<ConversationGraph>, DataError> {
    let data_kind = trace_data_kind(data);
    match data {
        DataArgs::TraceSynthetic(cfg) => {
            warn_missing_duration(rows, cfg);
            replay(cfg, seed, data_kind, status, |copy_salt, _st| {
                formats::trace_synthetic(rows, cfg, tokenizer, copy_salt)
            })
        }
        DataArgs::Mooncake(cfg) => {
            warn_missing_duration(rows, &cfg.trace);
            let mut builder = formats::mooncake_builder(cfg, seed)?;
            replay(&cfg.trace, seed, data_kind, status, |copy_salt, _st| {
                builder.reset(copy_salt);
                formats::mooncake(rows, cfg, tokenizer, &mut builder)
            })
        }
        DataArgs::Weka(cfg) => {
            warn_missing_duration(rows, &cfg.trace);
            let mut builder = formats::weka_builder(cfg, seed)?;
            replay(&cfg.trace, seed, data_kind, status, |copy_salt, st| {
                builder.reset(copy_salt);
                formats::weka(rows, cfg, tokenizer, copy_salt, &mut builder, st)
            })
        }
        DataArgs::Otel(cfg) => {
            warn_missing_duration(rows, &cfg.trace);
            replay(&cfg.trace, seed, data_kind, status, |_salt, _st| {
                formats::otel(rows, cfg)
            })
        }
        other => Err(DataError::Message(format!(
            "not a trace dataset: {other:?}"
        ))),
    }
}

/// Load trace rows, build per-format graphs, then run them through [`replay`]
/// to apply wait caps, session packing, copy placement, and time scaling.
pub async fn load_trace_graphs(
    data: &DataArgs,
    tokenizer: &dyn Tokenizer,
    seed: u64,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Vec<ConversationGraph>, DataError> {
    let data_kind = trace_data_kind(data);
    report_load_status(status, "Loading trace graphs");
    info!(data_kind, "loading trace graphs");
    let load_started = Instant::now();
    let rows = load_trace_raw_rows(data, status).await?;
    let graphs = build_trace_graphs_from_rows(data, &rows, tokenizer, seed, status)?;
    let elapsed_s = load_started.elapsed().as_secs_f64();
    info!(
        data_kind,
        graphs = graphs.len(),
        elapsed_s,
        "trace graphs ready"
    );
    Ok(graphs)
}

fn trace_source(data: &DataArgs) -> Result<(&'static str, DataArgs), DataError> {
    if !data.is_trace() {
        return Err(DataError::Message(format!("not a trace dataset: {data:?}")));
    }
    let data_kind = trace_data_kind(data);
    let source = match data {
        DataArgs::TraceSynthetic(cfg) => cfg.load_source_args(),
        DataArgs::Mooncake(cfg) => cfg.trace.load_source_args(),
        DataArgs::Weka(cfg) => cfg.trace.load_source_args(),
        DataArgs::Otel(cfg) => cfg.trace.load_source_args(),
        other => {
            return Err(DataError::Message(format!(
                "not a trace dataset: {other:?}"
            )));
        }
    };
    Ok((data_kind, source))
}

fn trace_data_kind(data: &DataArgs) -> &'static str {
    match data {
        DataArgs::TraceSynthetic(_) => "trace_synthetic",
        DataArgs::Mooncake(_) => "mooncake",
        DataArgs::Weka(_) => "weka",
        DataArgs::Otel(_) => "otel",
        _ => "trace",
    }
}

fn trace_source_label(source: &DataArgs) -> String {
    match source {
        DataArgs::JsonFile(file) => format!("json_file:{}", file.path),
        DataArgs::ParquetFile(file) => format!("parquet_file:{}", file.path),
        DataArgs::HuggingFace { source, .. } => format!("huggingface:{source}"),
        other => format!("{other:?}"),
    }
}

async fn load_trace_source_rows(
    data_kind: &str,
    source: &DataArgs,
    max_conversations: Option<usize>,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Vec<Map<String, Value>>, DataError> {
    let source_label = trace_source_label(source);
    report_load_status(status, format!("Loading trace rows ({source_label})"));
    info!(data_kind, source = %source_label, "loading trace source rows");
    let started = Instant::now();
    let rows = load_source(source, max_conversations, status).await?;
    let elapsed_s = started.elapsed().as_secs_f64();
    info!(
        data_kind,
        source = %source_label,
        rows = rows.len(),
        elapsed_s,
        "loaded trace source rows"
    );
    Ok(rows)
}

/// Emit a warning once per trace load if the configured duration column is
/// absent, since `schedule_turn=idle_gap`, derived requeue delays, and
/// concurrent-session packing would then treat every request as instantaneous
/// rather than erroring (duration is optional, not required).
fn warn_missing_duration(rows: &[Map<String, Value>], cfg: &TraceDataArgs) {
    let column = cfg.duration_column();
    let present = rows.iter().any(|row| {
        row.contains_key(&column)
            || row
                .get("requests")
                .and_then(Value::as_array)
                .is_some_and(|list| {
                    list.iter()
                        .any(|item| item.as_object().is_some_and(|o| o.contains_key(&column)))
                })
    });
    if !present {
        let packing =
            if cfg.min_concurrent_sessions.is_some() || cfg.max_concurrent_sessions.is_some() {
                " Concurrent-session packing cannot spread single-request sessions \
             without recorded durations; add a duration column to enable \
             min_concurrent_sessions/max_concurrent_sessions."
            } else {
                ""
            };
        warn!(
            column,
            "trace duration column is missing; schedule_turn=idle_gap and derived requeue delays will treat each request as instantaneous.{packing}"
        );
    }
}

/// Incremental session timing used by streaming trace sources. Matches [`replay`].
pub(crate) struct ReplayApplier {
    cfg: TraceDataArgs,
    packer: SessionTiming,
    scaler: SessionTiming,
    pass_offset: f64,
    copy_index: u32,
    copies: u32,
    wait: SessionTiming,
    copy_min: f64,
    copy_max: f64,
}

impl ReplayApplier {
    pub(crate) fn new(cfg: &TraceDataArgs) -> Self {
        Self {
            packer: SessionTiming::pack_only(
                cfg.min_concurrent_sessions,
                cfg.max_concurrent_sessions,
            ),
            scaler: SessionTiming::scale_only(cfg.time_scale),
            pass_offset: 0.0,
            copy_index: 0,
            copies: cfg.copies,
            wait: SessionTiming::wait_only(cfg.max_wait, cfg.max_session_wait),
            copy_min: f64::INFINITY,
            copy_max: f64::NEG_INFINITY,
            cfg: cfg.clone(),
        }
    }

    pub(crate) fn salt(&self, seed: u64) -> u64 {
        seed.wrapping_add(self.copy_index as u64 * 1_000_003)
    }

    /// Apply wait, pack, scale, and derived requeue delays to one
    /// conversation's timestamps.
    pub(crate) fn time_data(&mut self, data: &mut guidellm_schemas::ConversationGraphData) {
        if data.turns.is_empty() {
            return;
        }
        self.wait.apply_wait_caps(data);
        shift_graph_timestamps(data, self.pass_offset);
        if let Some(min_ts) = graph_min_timestamp(data) {
            self.copy_min = self.copy_min.min(min_ts);
        }
        if let Some(max_ts) = graph_max_timestamp(data) {
            self.copy_max = self.copy_max.max(max_ts);
        }
        self.packer.apply_pack(data);
        self.scaler.apply_scale(data);
        if self.cfg.calculate_requeue_delay {
            calculate_requeue_delays(data);
        }
    }

    /// Apply wait, pack, scale, and finalize one built graph.
    pub(crate) fn accept(
        &mut self,
        mut item: BuiltGraph,
    ) -> Result<Option<ConversationGraph>, DataError> {
        if item.data.turns.is_empty() {
            return Ok(None);
        }
        self.time_data(&mut item.data);
        Ok(Some(finalize(item)?))
    }

    /// Close the current copy and start the next. Returns false when no copies remain.
    pub(crate) fn finish_copy(&mut self) -> bool {
        if self.copy_min.is_finite() {
            self.pass_offset =
                self.copy_min + self.cfg.copy_offset * (self.copy_max - self.copy_min);
        }
        self.copy_index += 1;
        if self.copy_index >= self.copies {
            return false;
        }
        self.wait = SessionTiming::wait_only(self.cfg.max_wait, self.cfg.max_session_wait);
        self.copy_min = f64::INFINITY;
        self.copy_max = f64::NEG_INFINITY;
        true
    }
}

/// Run `build` once per configured copy, applying per-copy wait caps and
/// session packing, then placing each copy's timestamps after the previous
/// one (offset by `copy_offset` of its span), scaling, deriving between-turn
/// delays, and finalizing into graphs.
fn replay<F>(
    cfg: &TraceDataArgs,
    seed: u64,
    format: &str,
    status: &mut Option<&mut dyn LoadStatus>,
    mut build: F,
) -> Result<Vec<ConversationGraph>, DataError>
where
    F: FnMut(u64, &mut Option<&mut dyn LoadStatus>) -> Result<Vec<BuiltGraph>, DataError>,
{
    report_load_status(status, format!("Building {format} trace graphs"));
    info!(format, copies = cfg.copies, "building trace graphs");
    let build_started = Instant::now();
    let mut pass_offset = 0.0;
    let mut packer =
        SessionTiming::pack_only(cfg.min_concurrent_sessions, cfg.max_concurrent_sessions);
    let scaler = SessionTiming::scale_only(cfg.time_scale);
    let mut graphs = Vec::new();
    for copy_index in 0..cfg.copies {
        if cfg.copies > 1 {
            info!(
                format,
                copy_index,
                copies = cfg.copies,
                "building trace graph copy"
            );
        }
        let copy_salt = seed.wrapping_add(copy_index as u64 * 1_000_003);
        let built = build(copy_salt, status)?;
        let mut wait = SessionTiming::wait_only(cfg.max_wait, cfg.max_session_wait);
        let mut copy_min = f64::INFINITY;
        let mut copy_max = f64::NEG_INFINITY;
        for mut item in built {
            if item.data.turns.is_empty() {
                continue;
            }
            wait.apply_wait_caps(&mut item.data);
            shift_graph_timestamps(&mut item.data, pass_offset);
            if let Some(min_ts) = graph_min_timestamp(&item.data) {
                copy_min = copy_min.min(min_ts);
            }
            if let Some(max_ts) = graph_max_timestamp(&item.data) {
                copy_max = copy_max.max(max_ts);
            }
            packer.apply_pack(&mut item.data);
            scaler.apply_scale(&mut item.data);
            if cfg.calculate_requeue_delay {
                calculate_requeue_delays(&mut item.data);
            }
            graphs.push(finalize(item)?);
        }
        if copy_min.is_finite() {
            pass_offset = copy_min + cfg.copy_offset * (copy_max - copy_min);
        }
    }
    let elapsed_s = build_started.elapsed().as_secs_f64();
    info!(
        format,
        graphs = graphs.len(),
        elapsed_s,
        "built trace graphs"
    );
    Ok(graphs)
}

/// Pair interchange turn data with finalized requests and build the runtime graph.
fn finalize(built: BuiltGraph) -> Result<ConversationGraph, DataError> {
    let BuiltGraph { data, requests } = built;
    if data.turns.len() != requests.len() {
        return Err(DataError::Message(
            "trace graph turn/request length mismatch".into(),
        ));
    }
    let pairs = data.turns.into_iter().zip(requests).collect();
    Ok(ConversationGraph::from_turns(data.graph_id, pairs)?)
}

/// One single-turn graph per row, using the `prompt` object as the pooling payload.
pub async fn load_pooling_graphs(data: &DataArgs) -> Result<Vec<ConversationGraph>, DataError> {
    let mut status = None;
    let rows = load_source(data, None, &mut status).await?;
    let mut graphs = Vec::with_capacity(rows.len());
    for (index, row) in rows.into_iter().enumerate() {
        let prompt = row.get("prompt").cloned().ok_or_else(|| {
            DataError::Message(format!("row {index} missing pooling column 'prompt'"))
        })?;
        if !prompt.is_object() {
            return Err(DataError::Message(format!(
                "row {index} column 'prompt' must be an object"
            )));
        }
        let mut request = GenerationRequest::new("", 0, None);
        request.text = None;
        request.input_metrics = Default::default();
        request.pooling = Some(prompt);
        let turn = ConversationTurnData {
            node_id: format!("pool_{index}"),
            agent_id: "default".into(),
            parents: Vec::new(),
            columns: Map::new(),
            settings: None,
        };
        graphs.push(ConversationGraph::from_turns(
            Some(format!("pool-{index}")),
            vec![(turn, request)],
        )?);
    }
    Ok(graphs)
}

/// Read the raw rows backing a trace (JSON/JSONL file, Parquet file, or a
/// Hugging Face dataset snapshot).
async fn load_source(
    source: &DataArgs,
    max_conversations: Option<usize>,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Vec<Map<String, Value>>, DataError> {
    match source {
        DataArgs::JsonFile(file) => {
            read_json_rows(Path::new(&file.path), status, max_conversations)
        }
        DataArgs::ParquetFile(file) => {
            let mut rows = read_parquet_rows(Path::new(&file.path))?;
            if let Some(limit) = max_conversations {
                rows.truncate(limit);
            }
            Ok(rows)
        }
        DataArgs::HuggingFace {
            source,
            load_kwargs,
        } => load_hf_rows(source, load_kwargs, max_conversations, status).await,
        other => Err(DataError::Message(format!(
            "trace source must be json_file, parquet_file, or huggingface, got {other:?}"
        ))),
    }
}

/// Read either a top-level JSON array of objects or newline-delimited JSON
/// (one object per line), auto-detected from the first non-whitespace char:
/// `[` selects the array path, anything else selects JSONL.
///
/// Leading blank lines are skipped by concatenating them with the first content
/// line; the recorded line number is the first non-blank line so parse errors
/// still point at a real row. The row cap is checked before each parse so N
/// means exactly N rows.
pub(crate) fn read_json_rows(
    path: &Path,
    status: &mut Option<&mut dyn LoadStatus>,
    max_rows: Option<usize>,
) -> Result<Vec<Map<String, Value>>, DataError> {
    let file = std::fs::File::open(path)
        .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
    let file_bytes = file.metadata().map(|m| m.len()).ok();
    let mut reader = BufReader::new(file);
    let parse_started = Instant::now();
    let mut last_progress_log = parse_started;

    let mut first_line = String::new();
    let mut first_line_no = 0usize;
    while {
        let bytes = reader
            .read_line(&mut first_line)
            .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
        if bytes == 0 {
            false
        } else {
            first_line_no += 1;
            first_line.trim().is_empty()
        }
    } {}

    let trimmed_first = first_line.trim();
    if trimmed_first.is_empty() {
        return Ok(Vec::new());
    }

    if trimmed_first.starts_with('[') {
        report_load_status(
            status,
            format!(
                "Parsing JSON array {}",
                path.file_name().unwrap_or_default().to_string_lossy()
            ),
        );
        let mut content = first_line;
        reader
            .read_to_string(&mut content)
            .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
        let value: Value = serde_json::from_str(content.trim())
            .map_err(|e| DataError::Message(format!("json {}: {e}", path.display())))?;
        let arr = value
            .as_array()
            .ok_or_else(|| DataError::Message("json array expected".into()))?;
        let mut rows: Vec<Map<String, Value>> = arr
            .iter()
            .map(|item| {
                item.as_object()
                    .cloned()
                    .ok_or_else(|| DataError::Message("trace rows must be JSON objects".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(limit) = max_rows {
            rows.truncate(limit);
        }
        return Ok(rows);
    }

    let file_label = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());
    report_load_status(status, format!("Parsing {file_label}"));

    let mut rows = Vec::new();
    if max_rows != Some(0) {
        rows.push(parse_jsonl_object(path, first_line_no, trimmed_first)?);
    }
    let mut line_no = first_line_no;
    for line in reader.lines() {
        // Check before reading/parsing so a limit of N parses exactly N rows.
        if max_rows.is_some_and(|limit| rows.len() >= limit) {
            break;
        }
        line_no += 1;
        let line = line.map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        rows.push(parse_jsonl_object(path, line_no, trimmed)?);
        let now = Instant::now();
        if crate::load_progress::should_log_periodic_progress(
            rows.len(),
            rows.len().max(1),
            last_progress_log,
            now,
            250,
            500,
        ) {
            let elapsed_s = parse_started.elapsed().as_secs_f64();
            info!(
                file = %file_label,
                rows = rows.len(),
                file_bytes,
                elapsed_s,
                "parsing jsonl trace file"
            );
            report_load_status(
                status,
                format!("Parsing {file_label} ({} rows)", rows.len()),
            );
            last_progress_log = now;
        }
    }
    Ok(rows)
}

fn parse_jsonl_object(
    path: &Path,
    line_no: usize,
    line: &str,
) -> Result<Map<String, Value>, DataError> {
    let value: Value = serde_json::from_str(line)
        .map_err(|e| DataError::Message(format!("{}:{}: {e}", path.display(), line_no)))?;
    value.as_object().cloned().ok_or_else(|| {
        DataError::Message(format!(
            "{}:{}: trace rows must be JSON objects",
            path.display(),
            line_no
        ))
    })
}

/// Download selected Hugging Face snapshot files and return local paths.
pub(crate) async fn hf_snapshot_paths(
    repo: &str,
    load_kwargs: &Map<String, Value>,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Vec<std::path::PathBuf>, DataError> {
    let name = load_kwargs.get("name").and_then(Value::as_str);
    let api = hf_hub::api::tokio::ApiBuilder::new()
        .with_progress(false)
        .build()
        .map_err(|e| DataError::Message(e.to_string()))?;
    let dataset = api.dataset(repo.to_string());
    report_load_status(status, format!("Fetching Hugging Face metadata ({repo})"));
    let info = dataset
        .info()
        .await
        .map_err(|e| DataError::Message(format!("huggingface dataset '{repo}': {e}")))?;
    let files: Vec<String> = info.siblings.into_iter().map(|s| s.rfilename).collect();
    let selected = select_snapshot_files(&files, name)
        .map_err(|msg| DataError::Message(format!("huggingface dataset '{repo}': {msg}")))?;
    let file_count = selected.len();
    let cache = Cache::default();
    let cache_repo = cache.dataset(repo.to_string());
    let mut paths = Vec::new();
    for (file_index, file) in selected.into_iter().enumerate() {
        report_load_status(
            status,
            format!(
                "Downloading {file} ({}/{file_count}) from {repo}",
                file_index + 1
            ),
        );
        let progress = TracingDownloadProgress::new(
            "huggingface dataset",
            repo,
            &file,
            Some(file_index + 1),
            Some(file_count),
        );
        let path = fetch_hub_file(&dataset, &cache_repo, &file, progress)
            .await
            .map_err(|e| {
                DataError::Message(format!("huggingface dataset '{repo}' file '{file}': {e}"))
            })?;
        paths.push(path);
    }
    Ok(paths)
}

/// Download a Hugging Face dataset repo's selected snapshot files (via
/// [`select_snapshot_files`]) and parse them into rows.
pub(crate) async fn load_hf_rows(
    repo: &str,
    load_kwargs: &Map<String, Value>,
    max_conversations: Option<usize>,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Vec<Map<String, Value>>, DataError> {
    let name = load_kwargs.get("name").and_then(Value::as_str);
    let api = hf_hub::api::tokio::ApiBuilder::new()
        .with_progress(false)
        .build()
        .map_err(|e| DataError::Message(e.to_string()))?;
    let dataset = api.dataset(repo.to_string());
    report_load_status(status, format!("Fetching Hugging Face metadata ({repo})"));
    info!(repo, "fetching huggingface dataset metadata");
    let info = dataset
        .info()
        .await
        .map_err(|e| DataError::Message(format!("huggingface dataset '{repo}': {e}")))?;
    let files: Vec<String> = info.siblings.into_iter().map(|s| s.rfilename).collect();
    let selected = select_snapshot_files(&files, name)
        .map_err(|msg| DataError::Message(format!("huggingface dataset '{repo}': {msg}")))?;
    let file_count = selected.len();
    let cache = Cache::default();
    let cache_repo = cache.dataset(repo.to_string());
    info!(
        repo,
        config_name = name,
        files = file_count,
        cache_dir = %cache.path().display(),
        "selected huggingface trace snapshot files"
    );
    let mut rows = Vec::new();
    for (file_index, file) in selected.into_iter().enumerate() {
        // Stop before downloading another file once the row cap is reached.
        if max_conversations.is_some_and(|limit| rows.len() >= limit) {
            break;
        }
        report_load_status(
            status,
            format!(
                "Downloading {file} ({}/{file_count}) from {repo}",
                file_index + 1
            ),
        );
        let progress = TracingDownloadProgress::new(
            "huggingface dataset",
            repo,
            &file,
            Some(file_index + 1),
            Some(file_count),
        );
        let path = fetch_hub_file(&dataset, &cache_repo, &file, progress)
            .await
            .map_err(|e| {
                DataError::Message(format!("huggingface dataset '{repo}' file '{file}': {e}"))
            })?;
        let row_limit = max_conversations.map(|limit| limit.saturating_sub(rows.len()));
        let before = rows.len();
        if file.ends_with(".parquet") {
            report_load_status(status, format!("Parsing parquet {file}"));
            let mut chunk = read_parquet_rows(&path)?;
            if let Some(limit) = row_limit {
                chunk.truncate(limit);
            }
            rows.extend(chunk);
        } else {
            rows.extend(read_json_rows(&path, status, row_limit)?);
        }
        let rows_added = rows.len() - before;
        let total_rows = rows.len();
        info!(
            repo,
            file = %file,
            rows_added,
            total_rows,
            "parsed huggingface trace file"
        );
    }
    Ok(rows)
}

/// Pick JSON, JSONL, or Parquet snapshots from a dataset file list.
///
/// `name` is the Hugging Face config (`load_kwargs.name`), matching a root
/// file such as `mooncake.jsonl` or a directory such as `mooncake/`. When
/// several configs exist and `name` is omitted, this returns an error so
/// mixed traces are not concatenated. Shards of the chosen format are kept
/// in path order. JSONL is preferred over JSON, and JSON over Parquet, when
/// a config publishes more than one.
pub fn select_snapshot_files(files: &[String], name: Option<&str>) -> Result<Vec<String>, String> {
    let data: Vec<&str> = files
        .iter()
        .map(String::as_str)
        .filter(|path| is_snapshot_file(path))
        .collect();
    let chosen: Vec<&str> = if let Some(name) = name {
        data.into_iter()
            .filter(|path| snapshot_matches_name(path, name))
            .collect()
    } else {
        let mut configs = std::collections::BTreeSet::new();
        for path in &data {
            if let Some((dir, _)) = path.split_once('/') {
                configs.insert(dir);
            }
        }
        if configs.len() > 1 {
            return Err(format!(
                "multiple configs ({}); set load_kwargs.name",
                configs.into_iter().collect::<Vec<_>>().join(", ")
            ));
        }
        data
    };
    if chosen.is_empty() {
        return Err(
            "no JSON, JSONL, or Parquet snapshot (set load_kwargs.name when the repo has several configs)"
                .into(),
        );
    }
    let best = chosen
        .iter()
        .map(|path| snapshot_rank(path))
        .min()
        .unwrap_or(2);
    let mut out: Vec<String> = chosen
        .into_iter()
        .filter(|path| snapshot_rank(path) == best)
        .map(str::to_string)
        .collect();
    out.sort();
    Ok(out)
}

fn is_snapshot_file(path: &str) -> bool {
    path.ends_with(".jsonl") || path.ends_with(".json") || path.ends_with(".parquet")
}

fn snapshot_matches_name(path: &str, name: &str) -> bool {
    path == format!("{name}.json")
        || path == format!("{name}.jsonl")
        || path == format!("{name}.parquet")
        || path.starts_with(&format!("{name}/"))
}

fn snapshot_rank(path: &str) -> u8 {
    if path.ends_with(".jsonl") {
        0
    } else if path.ends_with(".json") {
        1
    } else {
        2
    }
}

pub(crate) fn read_parquet_rows(path: &Path) -> Result<Vec<Map<String, Value>>, DataError> {
    let file = std::fs::File::open(path)
        .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
    let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| DataError::Message(format!("parquet {}: {e}", path.display())))?
        .build()
        .map_err(|e| DataError::Message(format!("parquet {}: {e}", path.display())))?;
    let mut rows = Vec::new();
    for batch in reader {
        let batch =
            batch.map_err(|e| DataError::Message(format!("parquet {}: {e}", path.display())))?;
        rows.extend(rows_from_batch(
            &batch,
            &format!("parquet {}", path.display()),
        )?);
    }
    Ok(rows)
}

pub(crate) fn rows_from_batch(
    batch: &arrow::record_batch::RecordBatch,
    label: &str,
) -> Result<Vec<Map<String, Value>>, DataError> {
    let mut buf = Vec::new();
    let mut writer = arrow_json::ArrayWriter::new(&mut buf);
    writer
        .write(batch)
        .map_err(|e| DataError::Message(format!("{label}: {e}")))?;
    writer
        .finish()
        .map_err(|e| DataError::Message(format!("{label}: {e}")))?;
    let value: Value =
        serde_json::from_slice(&buf).map_err(|e| DataError::Message(format!("{label}: {e}")))?;
    let arr = value
        .as_array()
        .ok_or_else(|| DataError::Message(format!("{label}: expected a JSON array")))?;
    arr.iter()
        .map(|item| {
            item.as_object()
                .cloned()
                .ok_or_else(|| DataError::Message(format!("{label}: rows must be objects")))
        })
        .collect()
}

#[cfg(test)]
mod snapshot_tests {
    use super::{load_pooling_graphs, read_parquet_rows, select_snapshot_files};
    use guidellm_config::DataArgs;

    /// Config directories and root JSONL files select without a second registry.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn select_snapshot_files_picks_config_and_root_jsonl() {
        let mooncake = vec![
            "README.md".into(),
            "conversation/train-00000-of-00001.parquet".into(),
            "mooncake/train-00000-of-00001.parquet".into(),
        ];
        assert_eq!(
            select_snapshot_files(&mooncake, Some("mooncake")).unwrap(),
            vec!["mooncake/train-00000-of-00001.parquet".to_string()]
        );
        let err = select_snapshot_files(&mooncake, None).unwrap_err();
        assert!(err.contains("load_kwargs.name"));

        let synthetic = vec!["README.md".into(), "synthetic.jsonl".into()];
        assert_eq!(
            select_snapshot_files(&synthetic, None).unwrap(),
            vec!["synthetic.jsonl".to_string()]
        );
    }

    /// A local Parquet file becomes the same JSON objects as JSONL.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn parquet_rows_round_trip_numbers_and_lists() {
        use std::sync::Arc;

        use arrow::array::{Int64Array, ListArray, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use parquet::arrow::ArrowWriter;

        let hash_ids = ListArray::from_iter_primitive::<arrow::datatypes::Int64Type, _, _>(vec![
            Some(vec![Some(1), Some(2)]),
        ]);
        let batch = arrow::record_batch::RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("timestamp", DataType::Int64, false),
                Field::new("prompt", DataType::Utf8, false),
                Field::new(
                    "hash_ids",
                    DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
                    false,
                ),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![10])),
                Arc::new(StringArray::from(vec!["hello"])),
                Arc::new(hash_ids),
            ],
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!("guidellm-parquet-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rows.parquet");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let rows = read_parquet_rows(&path).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["timestamp"], 10);
        assert_eq!(rows[0]["prompt"], "hello");
        assert_eq!(rows[0]["hash_ids"], serde_json::json!([1, 2]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A JSONL `prompt` object becomes the pooling payload on one request.
    ///
    /// ## WRITTEN BY AI ##
    #[tokio::test]
    async fn pooling_jsonl_maps_prompt_column() {
        let dir = std::env::temp_dir().join(format!("guidellm-pool-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rows.jsonl");
        std::fs::write(
            &path,
            "{\"prompt\":{\"data\":{\"data\":\"https://example.com/a.tif\"},\"priority\":1}}\n",
        )
        .unwrap();
        let graphs = load_pooling_graphs(&DataArgs::JsonFile(guidellm_config::FileDataArgs {
            path: path.to_string_lossy().into_owned(),
            load_kwargs: Default::default(),
        }))
        .await
        .unwrap();
        assert_eq!(graphs.len(), 1);
        let request = &graphs[0].nodes.values().next().unwrap().request;
        assert!(request.text.is_none());
        assert_eq!(request.pooling.as_ref().unwrap()["priority"], 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
