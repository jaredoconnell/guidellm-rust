//! Open a [`GraphSource`] for any finite dataset.
//!
//! WEKA JSONL is read conversation by conversation. Other traces are built with
//! the existing batch loaders, then yielded one graph at a time. Columnar tables
//! yield one merged row at a time after the files are read.

use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use guidellm_config::{DataArgs, DataColumnMapperArgs, DataLoaderArgs, WekaTraceArgs};
use guidellm_schemas::ConversationGraph;
use guidellm_tokenizer::Tokenizer;

use crate::bind::{column_names, single_turn_graph, FieldBinding, TableGraphs};
use crate::blocking::run_blocking;
use crate::dataset::text_request;
use crate::feed::{GraphSource, VecSource};
use crate::files::load_columnar_rows;
use crate::load_progress::LoadStatus;
use crate::synthetic::SyntheticTextGenerator;
use crate::synthetic_audio::SyntheticAudioGenerator;
use crate::tar_samples::read_tar_prompts;
use crate::trace::load::{hf_snapshot_paths, load_pooling_graphs, load_trace_graphs};
use crate::trace::weka_stream::{paths_are_jsonl, weka_start_offsets, WekaJsonlSource};
use crate::DataError;

/// A dataset producer plus whether strategy cursors should repeat it.
pub struct OpenedSource {
    pub source: Box<dyn GraphSource>,
    /// When `--data-loader samples` is positive, cursors repeat the truncated set.
    pub cycle: bool,
    /// Turns built inside the conversation that has not been queued yet.
    pub in_progress: Arc<AtomicU64>,
    /// Scheduled root starts for a trace, in emission order. Empty otherwise.
    pub start_offsets: Vec<f64>,
    /// Synthetic text with no `samples` cap. The feed must keep its prefetch cap.
    pub indefinite: bool,
}

struct SyntheticSource {
    generator: SyntheticTextGenerator,
}

impl GraphSource for SyntheticSource {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError> {
        self.generator.next_graph().map(Some)
    }
}

struct SyntheticAudioSource {
    generator: SyntheticAudioGenerator,
}

impl GraphSource for SyntheticAudioSource {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError> {
        self.generator.next_graph().map(Some)
    }
}

struct TableSource {
    tables: TableGraphs,
}

impl GraphSource for TableSource {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError> {
        self.tables.next_graph()
    }
}

struct SampleLimit<S> {
    inner: S,
    samples: Option<usize>,
    yielded: usize,
}

impl<S: GraphSource> GraphSource for SampleLimit<S> {
    fn next_graph(&mut self) -> Result<Option<ConversationGraph>, DataError> {
        if self.samples.is_some_and(|limit| self.yielded >= limit) {
            return Ok(None);
        }
        match self.inner.next_graph()? {
            Some(graph) => {
                self.yielded += 1;
                Ok(Some(graph))
            }
            None => {
                if let Some(limit) = self.samples {
                    if self.yielded < limit {
                        return Err(DataError::Message(format!(
                            "requested {limit} samples, but only {} available",
                            self.yielded
                        )));
                    }
                }
                Ok(None)
            }
        }
    }
}

/// Build the streaming source for one benchmark run's finite data.
pub async fn open_graph_source(
    data: &[DataArgs],
    mapper: Option<&DataColumnMapperArgs>,
    loader: Option<&DataLoaderArgs>,
    tokenizer: Arc<dyn Tokenizer>,
    seed: u64,
    pooling: bool,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<OpenedSource, DataError> {
    let first = data
        .first()
        .ok_or_else(|| DataError::Message("no data configured".into()))?;
    let (samples, cycle) = sample_limit(loader);
    if let DataArgs::SyntheticText(cfg) = first {
        let generator = SyntheticTextGenerator::new(cfg.clone(), tokenizer, seed)?;
        let mut opened = finish(
            SyntheticSource { generator },
            samples,
            cycle,
            idle_progress(),
            Vec::new(),
        );
        // A positive samples cap makes the source finite. Otherwise it never ends.
        opened.indefinite = samples.is_none();
        return Ok(opened);
    }
    if let DataArgs::SyntheticAudio(cfg) = first {
        let generator = SyntheticAudioGenerator::new(cfg.clone(), seed)?;
        let mut opened = finish(
            SyntheticAudioSource { generator },
            samples,
            cycle,
            idle_progress(),
            Vec::new(),
        );
        opened.indefinite = samples.is_none();
        return Ok(opened);
    }
    if pooling {
        let graphs = load_pooling_graphs(first).await?;
        return Ok(finish(
            VecSource::new(graphs),
            samples,
            cycle,
            idle_progress(),
            Vec::new(),
        ));
    }
    if let DataArgs::Weka(cfg) = first {
        if let Some(paths) = weka_jsonl_paths(cfg, status).await? {
            let start_offsets = {
                let paths = paths.clone();
                let cfg = cfg.clone();
                run_blocking(move || weka_start_offsets(&paths, &cfg)).await?
            };
            let in_progress = Arc::new(AtomicU64::new(0));
            let source = WekaJsonlSource::open(
                paths,
                cfg.clone(),
                tokenizer,
                seed,
                Arc::clone(&in_progress),
            )?;
            return Ok(finish(source, samples, cycle, in_progress, start_offsets));
        }
    }
    if first.is_trace() {
        let graphs = load_trace_graphs(first, tokenizer.as_ref(), seed, status).await?;
        let start_offsets = root_offsets(&graphs);
        return Ok(finish(
            VecSource::new(graphs),
            samples,
            cycle,
            idle_progress(),
            start_offsets,
        ));
    }
    if data.iter().all(DataArgs::is_tar) {
        if mapper.is_some() {
            return Err(DataError::Message(
                "field mapping applies only to columnar datasets".into(),
            ));
        }
        let mut graphs = Vec::new();
        for source in data {
            let DataArgs::TarFile(file) = source else {
                continue;
            };
            let file = file.clone();
            for prompt in run_blocking(move || read_tar_prompts(&file)).await? {
                graphs.push(single_turn_graph(graphs.len(), text_request(prompt))?);
            }
        }
        if graphs.is_empty() {
            return Err(DataError::Message(
                "tar dataset produced no requests".into(),
            ));
        }
        return Ok(finish(
            VecSource::new(graphs),
            samples,
            cycle,
            idle_progress(),
            Vec::new(),
        ));
    }
    if !data.iter().all(DataArgs::is_columnar) {
        return Err(DataError::Message(
            "field binding is only for columnar datasets".into(),
        ));
    }
    let mut tables = Vec::new();
    for source in data {
        let rows = load_columnar_rows(source).await?;
        let columns = column_names(&rows);
        let binding =
            FieldBinding::resolve(&columns, mapper, matches!(source, DataArgs::TextFile(_)))?;
        tables.push((rows, binding));
    }
    Ok(finish(
        TableSource {
            tables: TableGraphs::new(tables)?,
        },
        samples,
        cycle,
        idle_progress(),
        Vec::new(),
    ))
}

fn finish<S: GraphSource + 'static>(
    source: S,
    samples: Option<usize>,
    cycle: bool,
    in_progress: Arc<AtomicU64>,
    start_offsets: Vec<f64>,
) -> OpenedSource {
    OpenedSource {
        source: Box::new(SampleLimit {
            inner: source,
            samples,
            yielded: 0,
        }),
        cycle,
        in_progress,
        start_offsets,
        indefinite: false,
    }
}

fn root_offsets(graphs: &[ConversationGraph]) -> Vec<f64> {
    graphs
        .iter()
        .filter_map(|graph| {
            let offset = graph
                .nodes
                .values()
                .filter_map(|node| node.settings.relative_timestamp)
                .fold(f64::INFINITY, f64::min);
            offset.is_finite().then_some(offset)
        })
        .collect()
}

fn idle_progress() -> Arc<AtomicU64> {
    Arc::new(AtomicU64::new(0))
}

fn sample_limit(loader: Option<&DataLoaderArgs>) -> (Option<usize>, bool) {
    match loader {
        Some(DataLoaderArgs::Pytorch { samples, .. }) if *samples > 0 => {
            (Some(*samples as usize), true)
        }
        _ => (None, false),
    }
}

async fn weka_jsonl_paths(
    cfg: &WekaTraceArgs,
    status: &mut Option<&mut dyn LoadStatus>,
) -> Result<Option<Vec<std::path::PathBuf>>, DataError> {
    let source = cfg.trace.load_source_args();
    match &source {
        DataArgs::JsonFile(file) => {
            let path = std::path::PathBuf::from(&file.path);
            if paths_are_jsonl(std::slice::from_ref(&path)) {
                Ok(Some(vec![path]))
            } else {
                Ok(None)
            }
        }
        DataArgs::HuggingFace {
            source,
            load_kwargs,
        } => {
            let paths = hf_snapshot_paths(source, load_kwargs, status).await?;
            if paths_are_jsonl(&paths) {
                Ok(Some(paths))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}
