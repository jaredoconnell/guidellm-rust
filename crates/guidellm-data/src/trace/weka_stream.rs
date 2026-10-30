//! Stream WEKA JSONL one conversation at a time.
//!
//! The first row's minimum timestamp is the origin, matching an in-order file's
//! global minimum. Later rows that start earlier log a warning and keep the
//! origin already used for graphs that were emitted.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use guidellm_config::WekaTraceArgs;
use guidellm_schemas::ConversationGraph;
use guidellm_tokenizer::Tokenizer;
use std::time::Instant;
use tracing::{info, warn};

use crate::feed::GraphSource;
use crate::trace::formats::{
    weka_builder, weka_conversation, weka_row_origin, weka_timing_data, WekaBuildCtx, WekaColumns,
};
use crate::trace::load::ReplayApplier;
use crate::trace::prompt::HashPromptBuilder;
use crate::trace::session::graph_min_timestamp;
use crate::DataError;

pub struct WekaJsonlSource {
    paths: Vec<PathBuf>,
    path_index: usize,
    reader: Option<BufReader<File>>,
    cfg: WekaTraceArgs,
    tokenizer: std::sync::Arc<dyn Tokenizer>,
    seed: u64,
    builder: HashPromptBuilder,
    replay: ReplayApplier,
    origin: Option<f64>,
    id_col: String,
    ts: String,
    cols: WekaColumns,
    line_no: usize,
    graphs_built: usize,
    turns_built: u64,
    last_progress: Instant,
    in_progress: Arc<AtomicU64>,
}

impl WekaJsonlSource {
    pub fn open(
        paths: Vec<PathBuf>,
        cfg: WekaTraceArgs,
        tokenizer: std::sync::Arc<dyn Tokenizer>,
        seed: u64,
        in_progress: Arc<AtomicU64>,
    ) -> Result<Self, DataError> {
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
        let mut source = Self {
            paths,
            path_index: 0,
            reader: None,
            builder: weka_builder(&cfg, seed)?,
            replay: ReplayApplier::new(&cfg.trace),
            origin: None,
            id_col,
            ts,
            cols,
            line_no: 0,
            graphs_built: 0,
            turns_built: 0,
            last_progress: Instant::now(),
            cfg,
            tokenizer,
            seed,
            in_progress,
        };
        source.open_current()?;
        Ok(source)
    }

    fn open_current(&mut self) -> Result<(), DataError> {
        if self.path_index >= self.paths.len() {
            self.reader = None;
            return Ok(());
        }
        let path = &self.paths[self.path_index];
        let file = File::open(path)
            .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
        self.reader = Some(BufReader::new(file));
        self.line_no = 0;
        Ok(())
    }

    fn next_row(&mut self) -> Result<Option<serde_json::Value>, DataError> {
        loop {
            let Some(reader) = self.reader.as_mut() else {
                return Ok(None);
            };
            let mut line = String::new();
            let bytes = reader
                .read_line(&mut line)
                .map_err(|e| DataError::Message(format!("read jsonl: {e}")))?;
            if bytes == 0 {
                self.path_index += 1;
                self.open_current()?;
                if self.reader.is_none() {
                    return Ok(None);
                }
                continue;
            }
            self.line_no += 1;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if self.line_no == 1 && trimmed.starts_with('[') {
                return Err(DataError::Message(
                    "streaming WEKA load expects JSONL, not a JSON array".into(),
                ));
            }
            if self.line_no == 1
                || Instant::now().duration_since(self.last_progress)
                    >= std::time::Duration::from_secs(5)
            {
                info!(
                    line = self.line_no,
                    bytes = trimmed.len(),
                    "parsing weka conversation"
                );
            }
            let value: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
                DataError::Message(format!(
                    "{}:{}: {e}",
                    self.paths
                        .get(self.path_index)
                        .map(|p| p.display().to_string())
                        .unwrap_or_default(),
                    self.line_no
                ))
            })?;
            return Ok(Some(value));
        }
    }

    fn rewind_copies(&mut self) -> Result<bool, DataError> {
        if !self.replay.finish_copy() {
            return Ok(false);
        }
        self.builder = weka_builder(&self.cfg, self.replay.salt(self.seed))?;
        self.path_index = 0;
        self.origin = None;
        self.open_current()?;
        Ok(true)
    }
}

impl GraphSource for WekaJsonlSource {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError> {
        loop {
            let Some(value) = self.next_row()? else {
                if self.rewind_copies()? {
                    continue;
                }
                return Ok(None);
            };
            let row = value
                .as_object()
                .ok_or_else(|| DataError::Message("trace rows must be JSON objects".into()))?;
            if let Some(min_t) = weka_row_origin(row, &self.ts) {
                match self.origin {
                    None => self.origin = Some(min_t),
                    Some(origin) if min_t < origin => {
                        warn!(
                            "WEKA conversation starts earlier than previously seen timestamps; relative timestamps of later conversations may be misaligned"
                        );
                    }
                    _ => {}
                }
            }
            let origin = self.origin.unwrap_or(0.0);
            let salt = self.replay.salt(self.seed);
            self.in_progress.store(0, Ordering::Relaxed);
            let progress = Arc::clone(&self.in_progress);
            let mut on_turn = move || {
                progress.fetch_add(1, Ordering::Relaxed);
            };
            let Some(built) = weka_conversation(
                row,
                &self.cfg,
                self.tokenizer.as_ref(),
                salt,
                &mut self.builder,
                origin,
                &mut WekaBuildCtx {
                    id_col: &self.id_col,
                    ts: &self.ts,
                    cols: &self.cols,
                    on_turn: &mut on_turn,
                },
            )?
            else {
                continue;
            };
            if let Some(graph) = self.replay.accept(built)? {
                self.graphs_built += 1;
                self.turns_built += graph.nodes.len() as u64;
                let now = Instant::now();
                if self.graphs_built == 1
                    || now.duration_since(self.last_progress) >= std::time::Duration::from_secs(5)
                {
                    info!(
                        graphs = self.graphs_built,
                        turns = self.turns_built,
                        "buffering weka graphs"
                    );
                    self.last_progress = now;
                }
                return Ok(Some(graph));
            }
        }
    }
}

/// Root timestamps for every conversation the streaming loader would emit.
///
/// Reads timestamps only. Prompt text is not built. The order matches
/// [`WekaJsonlSource`], including copies. A root whose trace time is 0 stays at 0.
pub fn weka_start_offsets(paths: &[PathBuf], cfg: &WekaTraceArgs) -> Result<Vec<f64>, DataError> {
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
    let mut replay = ReplayApplier::new(&cfg.trace);
    let mut offsets = Vec::new();
    loop {
        let mut origin: Option<f64> = None;
        for path in paths {
            let file = File::open(path)
                .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
            for (line_no, line) in BufReader::new(file).lines().enumerate() {
                let line = line.map_err(|e| DataError::Message(format!("read jsonl: {e}")))?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if line_no == 0 && trimmed.starts_with('[') {
                    return Err(DataError::Message(
                        "streaming WEKA load expects JSONL, not a JSON array".into(),
                    ));
                }
                let value: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
                    DataError::Message(format!("{}:{}: {e}", path.display(), line_no + 1))
                })?;
                let row = value
                    .as_object()
                    .ok_or_else(|| DataError::Message("trace rows must be JSON objects".into()))?;
                if let Some(min_t) = weka_row_origin(row, &ts) {
                    if origin.is_none() {
                        origin = Some(min_t);
                    }
                }
                let Some(mut data) =
                    weka_timing_data(row, cfg, origin.unwrap_or(0.0), &id_col, &ts, &cols)?
                else {
                    continue;
                };
                replay.time_data(&mut data);
                if let Some(offset) = graph_min_timestamp(&data) {
                    offsets.push(offset);
                }
            }
        }
        if !replay.finish_copy() {
            break;
        }
    }
    Ok(offsets)
}

/// True when every selected snapshot file is JSONL (streamable line by line).
pub fn paths_are_jsonl(paths: &[PathBuf]) -> bool {
    !paths.is_empty()
        && paths.iter().all(|path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
        })
}
