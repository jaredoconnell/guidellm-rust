//! Columnar file readers. These produce named-field rows and nothing else.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use guidellm_config::DataArgs;
use serde_json::{Map, Value};

use crate::arrow_rows::rows_from_batch;
use crate::blocking::run_blocking;
use crate::trace::load::{load_hf_rows, read_json_rows, read_parquet_rows};
use crate::DataError;

pub(crate) fn check_split(kwargs: &Map<String, Value>) -> Result<(), DataError> {
    match kwargs.get("split").and_then(Value::as_str) {
        None | Some("train") => Ok(()),
        Some(split) => Err(DataError::Message(format!(
            "unsupported split '{split}'; a local file has only the 'train' split"
        ))),
    }
}

fn require_file(path: &Path, suffixes: &[&str], label: &str) -> Result<(), DataError> {
    if !path.is_file() {
        return Err(DataError::Message(format!(
            "unsupported data for {label}, expected a local {} file, got {}",
            suffixes.join(" or "),
            path.display()
        )));
    }
    let ok = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            suffixes
                .iter()
                .any(|suffix| ext.eq_ignore_ascii_case(suffix))
        });
    if !ok {
        return Err(DataError::Message(format!(
            "unsupported data for {label}, expected a local {} file, got {}",
            suffixes.join(" or "),
            path.display()
        )));
    }
    Ok(())
}

pub(crate) fn read_text_rows(path: &Path) -> Result<Vec<Map<String, Value>>, DataError> {
    require_file(path, &["txt", "text"], "text_file")?;
    let mut text = String::new();
    File::open(path)
        .and_then(|mut file| file.read_to_string(&mut text))
        .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
    let mut rows = Vec::new();
    let mut start = 0;
    for (index, ch) in text.char_indices() {
        if ch == '\n' {
            let end = index + ch.len_utf8();
            let mut row = Map::new();
            row.insert("text".into(), Value::String(text[start..end].to_string()));
            rows.push(row);
            start = end;
        }
    }
    if start < text.len() {
        let mut row = Map::new();
        row.insert("text".into(), Value::String(text[start..].to_string()));
        rows.push(row);
    }
    Ok(rows)
}

pub(crate) fn read_csv_rows(
    path: &Path,
    kwargs: &Map<String, Value>,
) -> Result<Vec<Map<String, Value>>, DataError> {
    require_file(path, &["csv"], "csv_file")?;
    check_split(kwargs)?;
    let delimiter = match kwargs.get("delimiter").and_then(Value::as_str) {
        None => b',',
        Some(value) => {
            let mut chars = value.chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) if ch.is_ascii() => ch as u8,
                _ => {
                    return Err(DataError::Message(
                        "csv delimiter must be a single ASCII character".into(),
                    ));
                }
            }
        }
    };
    let file = File::open(path)
        .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .from_reader(file);
    let headers = reader
        .headers()
        .map_err(|e| DataError::Message(format!("csv {}: {e}", path.display())))?
        .iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    if headers.is_empty() {
        return Err(DataError::Message(format!(
            "csv {}: a header row is required",
            path.display()
        )));
    }
    let mut rows = Vec::new();
    for record in reader.records() {
        let record =
            record.map_err(|e| DataError::Message(format!("csv {}: {e}", path.display())))?;
        let mut row = Map::new();
        for (header, value) in headers.iter().zip(record.iter()) {
            row.insert(header.clone(), Value::String(value.to_string()));
        }
        rows.push(row);
    }
    Ok(rows)
}

pub(crate) fn read_arrow_rows(path: &Path) -> Result<Vec<Map<String, Value>>, DataError> {
    require_file(path, &["arrow"], "arrow_file")?;
    let file = File::open(path)
        .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
    let reader = arrow::ipc::reader::FileReader::try_new(file, None)
        .map_err(|e| DataError::Message(format!("arrow {}: {e}", path.display())))?;
    let mut rows = Vec::new();
    for batch in reader {
        let batch =
            batch.map_err(|e| DataError::Message(format!("arrow {}: {e}", path.display())))?;
        rows.extend(rows_from_batch(
            &batch,
            &format!("arrow {}", path.display()),
        )?);
    }
    Ok(rows)
}

pub(crate) async fn load_columnar_rows(
    data: &DataArgs,
) -> Result<Vec<Map<String, Value>>, DataError> {
    match data {
        DataArgs::TextFile(file) => {
            check_split(&file.load_kwargs)?;
            let path = PathBuf::from(&file.path);
            run_blocking(move || read_text_rows(&path)).await
        }
        DataArgs::CsvFile(file) => {
            let path = PathBuf::from(&file.path);
            let kwargs = file.load_kwargs.clone();
            run_blocking(move || read_csv_rows(&path, &kwargs)).await
        }
        DataArgs::ArrowFile(file) => {
            check_split(&file.load_kwargs)?;
            let path = PathBuf::from(&file.path);
            run_blocking(move || read_arrow_rows(&path)).await
        }
        DataArgs::JsonFile(file) => {
            check_split(&file.load_kwargs)?;
            let path = PathBuf::from(&file.path);
            run_blocking(move || {
                require_file(&path, &["json", "jsonl"], "json_file")?;
                read_json_rows(&path, None, &mut |_message: String| {})
            })
            .await
        }
        DataArgs::ParquetFile(file) => {
            check_split(&file.load_kwargs)?;
            let path = PathBuf::from(&file.path);
            run_blocking(move || {
                require_file(&path, &["parquet"], "parquet_file")?;
                read_parquet_rows(&path)
            })
            .await
        }
        DataArgs::DbFile(file) => {
            let uri = file.uri.clone();
            let kwargs = file.load_kwargs.clone();
            run_blocking(move || crate::db::read_db_rows(&uri, &kwargs)).await
        }
        DataArgs::HuggingFace {
            source,
            load_kwargs,
        } => {
            let mut status = None;
            load_hf_rows(source, load_kwargs, None, &mut status).await
        }
        other => Err(DataError::Message(format!(
            "not a columnar dataset: {other:?}"
        ))),
    }
}
