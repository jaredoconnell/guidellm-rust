//! Load a trace `--data` value into runtime conversation graphs.

use std::path::Path;
use std::time::Instant;

use guidellm_config::{DataArgs, TraceDataArgs};
use guidellm_schemas::{ConversationGraph, ConversationTurnData, GenerationRequest};
use guidellm_tokenizer::Tokenizer;
use serde_json::{Map, Value};
use tracing::{info, warn};

use crate::trace::formats::{self, BuiltGraph};
use crate::trace::session::{
    graph_max_timestamp, graph_min_timestamp, shift_graph_timestamps, SessionTiming,
};
use crate::DataError;

/// Load trace rows, build per-format graphs, then run them through [`replay`]
/// to apply wait caps, session packing, copy placement, and time scaling.
pub async fn load_trace_graphs(
    data: &DataArgs,
    tokenizer: &dyn Tokenizer,
    seed: u64,
) -> Result<Vec<ConversationGraph>, DataError> {
    let data_kind = trace_data_kind(data);
    info!(data_kind, "loading trace graphs");
    let load_started = Instant::now();
    let graphs = match data {
        DataArgs::TraceSynthetic(cfg) => {
            let source = cfg.load_source_args();
            let rows = load_trace_source_rows(data_kind, &source).await?;
            warn_missing_duration(&rows, &cfg.duration_column());
            replay(cfg, seed, data_kind, |copy_salt| {
                formats::trace_synthetic(&rows, cfg, tokenizer, copy_salt)
            })?
        }
        DataArgs::Mooncake(cfg) => {
            let source = cfg.trace.load_source_args();
            let rows = load_trace_source_rows(data_kind, &source).await?;
            warn_missing_duration(&rows, &cfg.trace.duration_column());
            let mut builder = formats::mooncake_builder(cfg, seed);
            replay(&cfg.trace, seed, data_kind, |copy_salt| {
                builder.reset(copy_salt);
                formats::mooncake(&rows, cfg, tokenizer, &mut builder)
            })?
        }
        DataArgs::Weka(cfg) => {
            let source = cfg.trace.load_source_args();
            let rows = load_trace_source_rows(data_kind, &source).await?;
            warn_missing_duration(&rows, &cfg.trace.duration_column());
            let mut builder = formats::weka_builder(cfg, seed);
            replay(&cfg.trace, seed, data_kind, |copy_salt| {
                builder.reset(copy_salt);
                formats::weka(&rows, cfg, tokenizer, copy_salt, &mut builder)
            })?
        }
        DataArgs::Otel(cfg) => {
            let source = cfg.trace.load_source_args();
            let rows = load_trace_source_rows(data_kind, &source).await?;
            warn_missing_duration(&rows, &cfg.trace.duration_column());
            replay(&cfg.trace, seed, data_kind, |_salt| {
                formats::otel(&rows, cfg)
            })?
        }
        other => {
            return Err(DataError::Message(format!(
                "not a trace dataset: {other:?}"
            )));
        }
    };
    let elapsed_s = load_started.elapsed().as_secs_f64();
    info!(
        data_kind,
        graphs = graphs.len(),
        elapsed_s,
        "trace graphs ready"
    );
    Ok(graphs)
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
) -> Result<Vec<Map<String, Value>>, DataError> {
    let source_label = trace_source_label(source);
    info!(data_kind, source = %source_label, "loading trace source rows");
    let started = Instant::now();
    let rows = load_source(source).await?;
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
/// absent, since `schedule_turn=idle_gap` would then treat every request as
/// instantaneous rather than erroring (duration is optional, not required).
fn warn_missing_duration(rows: &[Map<String, Value>], column: &str) {
    let present = rows.iter().any(|row| {
        row.contains_key(column)
            || row
                .get("requests")
                .and_then(Value::as_array)
                .is_some_and(|list| {
                    list.iter()
                        .any(|item| item.as_object().is_some_and(|o| o.contains_key(column)))
                })
    });
    if !present {
        warn!(
            column,
            "trace duration column is missing; schedule_turn=idle_gap will treat each request as instantaneous"
        );
    }
}

/// Run `build` once per configured copy, applying per-copy wait caps and
/// session packing, then placing each copy's timestamps after the previous
/// one (offset by `copy_offset` of its span) before finalizing into graphs.
fn replay<F>(
    cfg: &TraceDataArgs,
    seed: u64,
    format: &str,
    mut build: F,
) -> Result<Vec<ConversationGraph>, DataError>
where
    F: FnMut(u64) -> Result<Vec<BuiltGraph>, DataError>,
{
    info!(format, copies = cfg.copies, "building trace graphs");
    let build_started = Instant::now();
    let mut pass_offset = 0.0;
    let mut packer = SessionTiming::pack_only(cfg.min_concurrent_sessions);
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
        let built = build(copy_salt)?;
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
    let rows = load_source(data).await?;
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
async fn load_source(source: &DataArgs) -> Result<Vec<Map<String, Value>>, DataError> {
    match source {
        DataArgs::JsonFile(file) => read_json_rows(Path::new(&file.path)),
        DataArgs::ParquetFile(file) => read_parquet_rows(Path::new(&file.path)),
        DataArgs::HuggingFace {
            source,
            load_kwargs,
        } => load_hf_rows(source, load_kwargs).await,
        other => Err(DataError::Message(format!(
            "trace source must be json_file, parquet_file, or huggingface, got {other:?}"
        ))),
    }
}

/// Read either a top-level JSON array of objects or newline-delimited JSON
/// (one object per line), auto-detected from the first non-whitespace char.
pub(crate) fn read_json_rows(path: &Path) -> Result<Vec<Map<String, Value>>, DataError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        let value: Value = serde_json::from_str(trimmed)
            .map_err(|e| DataError::Message(format!("json {}: {e}", path.display())))?;
        let arr = value
            .as_array()
            .ok_or_else(|| DataError::Message("json array expected".into()))?;
        return arr
            .iter()
            .map(|item| {
                item.as_object()
                    .cloned()
                    .ok_or_else(|| DataError::Message("trace rows must be JSON objects".into()))
            })
            .collect();
    }
    let mut rows = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line)
            .map_err(|e| DataError::Message(format!("{}:{}: {e}", path.display(), line_no + 1)))?;
        let obj = value.as_object().cloned().ok_or_else(|| {
            DataError::Message(format!(
                "{}:{}: trace rows must be JSON objects",
                path.display(),
                line_no + 1
            ))
        })?;
        rows.push(obj);
    }
    Ok(rows)
}

/// Download a Hugging Face dataset repo's selected snapshot files (via
/// [`select_snapshot_files`]) and parse them into rows.
pub(crate) async fn load_hf_rows(
    repo: &str,
    load_kwargs: &Map<String, Value>,
) -> Result<Vec<Map<String, Value>>, DataError> {
    let name = load_kwargs.get("name").and_then(Value::as_str);
    let api = hf_hub::api::tokio::ApiBuilder::new()
        .with_progress(false)
        .build()
        .map_err(|e| DataError::Message(e.to_string()))?;
    let dataset = api.dataset(repo.to_string());
    info!(repo, "fetching huggingface dataset metadata");
    let info = dataset
        .info()
        .await
        .map_err(|e| DataError::Message(format!("huggingface dataset '{repo}': {e}")))?;
    let files: Vec<String> = info.siblings.into_iter().map(|s| s.rfilename).collect();
    let selected = select_snapshot_files(&files, name)
        .map_err(|msg| DataError::Message(format!("huggingface dataset '{repo}': {msg}")))?;
    info!(
        repo,
        config_name = name,
        files = selected.len(),
        "selected huggingface trace snapshot files"
    );
    let mut rows = Vec::new();
    for file in selected {
        info!(repo, file = %file, "downloading huggingface trace file");
        let path = dataset.get(&file).await.map_err(|e| {
            DataError::Message(format!("huggingface dataset '{repo}' file '{file}': {e}"))
        })?;
        let before = rows.len();
        if file.ends_with(".parquet") {
            rows.extend(read_parquet_rows(&path)?);
        } else {
            rows.extend(read_json_rows(&path)?);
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
