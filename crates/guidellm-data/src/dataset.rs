//! Finite datasets: columnar tables and tar samples.

use guidellm_config::{DataArgs, DataColumnMapperArgs, DataLoaderArgs};
use tracing::debug;

use crate::bind::{
    apply_samples, column_names, graphs_from_tables, single_turn_graph, FieldBinding, GraphSequence,
};
use crate::blocking::run_blocking;
use crate::files::load_columnar_rows;
use crate::tar_samples::read_tar_prompts;
use crate::DataError;
use guidellm_schemas::GenerationRequest;

/// Load a finite (non-synthetic, non-trace) dataset into a [`GraphSequence`]:
/// either a tar of plain-text prompts, or one or more columnar tables merged
/// via [`FieldBinding`]. `samples` from `loader` controls truncation/cycling.
pub async fn load_finite_dataset(
    data: &[DataArgs],
    mapper: Option<&DataColumnMapperArgs>,
    loader: Option<&DataLoaderArgs>,
) -> Result<GraphSequence, DataError> {
    if let Some(DataLoaderArgs::Pytorch {
        shuffle,
        num_workers,
        ..
    }) = loader
    {
        if *shuffle || *num_workers != 1 {
            debug!("data_loader shuffle and num_workers are ignored");
        }
    }
    let samples = match loader {
        Some(DataLoaderArgs::Pytorch { samples, .. }) => *samples,
        None => -1,
    };
    if data.iter().all(DataArgs::is_tar) {
        if mapper.is_some() {
            return Err(DataError::Message(
                "field mapping applies only to columnar datasets".into(),
            ));
        }
        let mut prompts = Vec::new();
        for source in data {
            let DataArgs::TarFile(file) = source else {
                continue;
            };
            let file = file.clone();
            prompts.extend(run_blocking(move || read_tar_prompts(&file)).await?);
        }
        let mut graphs = Vec::new();
        for prompt in prompts {
            let request = text_request(prompt);
            graphs.push(single_turn_graph(graphs.len(), request)?);
        }
        if graphs.is_empty() {
            return Err(DataError::Message(
                "tar dataset produced no requests".into(),
            ));
        }
        return apply_samples(graphs, samples);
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
    let graphs = graphs_from_tables(tables)?;
    apply_samples(graphs, samples)
}

/// Build a single-turn request from a plain-text tar sample, with input
/// metrics derived from the text itself (no token count is known).
pub(crate) fn text_request(prompt: String) -> GenerationRequest {
    // Compute metrics from `prompt` before moving it into the request, instead
    // of cloning it back out of `request.text` afterward.
    let input = guidellm_schemas::UsageMetrics {
        text_characters: Some(prompt.chars().count() as u64),
        text_words: Some(prompt.split_whitespace().count() as u64),
        ..Default::default()
    };
    let mut request = GenerationRequest::new(prompt, 0, None);
    request.input_metrics = input;
    request
}
