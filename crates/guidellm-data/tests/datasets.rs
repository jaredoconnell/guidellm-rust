//! Columnar loaders, tar samples, SQLite, and field binding.
//!
//! ## WRITTEN BY AI ##

use std::path::PathBuf;

use guidellm_config::{DataArgs, DataColumnMapperArgs, DbFileDataArgs, FileDataArgs};
use guidellm_data::load_finite_dataset;
use serde_json::{json, Map};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("guidellm-{name}-{}-{}", std::process::id(), name));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn file_args(path: PathBuf) -> FileDataArgs {
    FileDataArgs {
        path: path.to_string_lossy().into_owned(),
        load_kwargs: Map::new(),
    }
}

/// A text file becomes one request per line, including the newline.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn text_file_keeps_newlines() {
    let dir = temp_dir("text");
    let path = dir.join("prompts.txt");
    std::fs::write(&path, "hello\nworld").unwrap();
    let sequence = load_finite_dataset(&[DataArgs::TextFile(file_args(path))], None, None)
        .await
        .unwrap();
    let mut sequence = sequence;
    assert_eq!(
        sequence
            .next_graph()
            .unwrap()
            .nodes
            .values()
            .next()
            .unwrap()
            .request
            .text
            .as_deref(),
        Some("hello\n")
    );
    assert_eq!(
        sequence
            .next_graph()
            .unwrap()
            .nodes
            .values()
            .next()
            .unwrap()
            .request
            .text
            .as_deref(),
        Some("world")
    );
    assert!(sequence.next_graph().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A wrong suffix is rejected before rows are read.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn text_file_rejects_wrong_suffix() {
    let dir = temp_dir("text-bad");
    let path = dir.join("prompts.csv");
    std::fs::write(&path, "hello\n").unwrap();
    let err = load_finite_dataset(&[DataArgs::TextFile(file_args(path))], None, None)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("text_file"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A missing file is an error.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn csv_file_missing_is_an_error() {
    let err = load_finite_dataset(
        &[DataArgs::CsvFile(file_args(PathBuf::from(
            "/tmp/guidellm-missing-dataset.csv",
        )))],
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("csv"));
}

/// CSV `prompt` is the default prompt column, and output token counts are kept.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn csv_default_prompt_and_output_tokens() {
    let dir = temp_dir("csv");
    let path = dir.join("rows.csv");
    std::fs::write(&path, "prompt,output_tokens_count\nhello,12\n").unwrap();
    let mut sequence = load_finite_dataset(&[DataArgs::CsvFile(file_args(path))], None, None)
        .await
        .unwrap();
    let request = sequence
        .next_graph()
        .unwrap()
        .nodes
        .values()
        .next()
        .unwrap()
        .request
        .clone();
    assert_eq!(request.text.as_deref(), Some("hello"));
    assert_eq!(request.output_metrics.text_tokens, Some(12));
    assert_eq!(request.input_metrics.text_words, Some(1));
    let _ = std::fs::remove_dir_all(&dir);
}

/// An explicit column name overrides the default prompt column.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn explicit_column_name_is_the_prompt() {
    let dir = temp_dir("map");
    let path = dir.join("rows.csv");
    std::fs::write(&path, "question,prompt\nfrom-question,from-prompt\n").unwrap();
    let mut mappings = Map::new();
    mappings.insert("text_column".into(), json!("question"));
    let mapper = DataColumnMapperArgs::Generative {
        column_mappings: Some(mappings),
    };
    let mut sequence =
        load_finite_dataset(&[DataArgs::CsvFile(file_args(path))], Some(&mapper), None)
            .await
            .unwrap();
    let request = sequence
        .next_graph()
        .unwrap()
        .nodes
        .values()
        .next()
        .unwrap()
        .request
        .clone();
    assert_eq!(request.text.as_deref(), Some("from-question"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A table with no prompt-like column fails and names the columns it did find.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn missing_prompt_column_lists_columns() {
    let dir = temp_dir("nocol");
    let path = dir.join("rows.csv");
    std::fs::write(&path, "label\nnope\n").unwrap();
    let err = load_finite_dataset(&[DataArgs::CsvFile(file_args(path))], None, None)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("label"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A messages list is copied onto the request, including ShareGPT fields.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn message_list_is_copied() {
    let dir = temp_dir("messages");
    let path = dir.join("rows.jsonl");
    std::fs::write(
        &path,
        "{\"messages\":[{\"from\":\"human\",\"value\":\"hi\"}]}\n",
    )
    .unwrap();
    let mut sequence = load_finite_dataset(&[DataArgs::JsonFile(file_args(path))], None, None)
        .await
        .unwrap();
    let request = sequence
        .next_graph()
        .unwrap()
        .nodes
        .values()
        .next()
        .unwrap()
        .request
        .clone();
    assert!(request.text.is_none());
    assert_eq!(request.messages.as_ref().unwrap()[0]["role"], "user");
    assert_eq!(request.messages.as_ref().unwrap()[0]["content"], "hi");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two tables zip by index. The first prompt wins; the second supplies tokens.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn two_columnar_sources_zip_by_index() {
    let dir = temp_dir("zip");
    let prompts = dir.join("prompts.csv");
    let counts = dir.join("counts.csv");
    std::fs::write(&prompts, "prompt\none\ntwo\n").unwrap();
    std::fs::write(
        &counts,
        "prompt,output_tokens_count\nignored,4\nignored,9\n",
    )
    .unwrap();
    let mut sequence = load_finite_dataset(
        &[
            DataArgs::CsvFile(file_args(prompts)),
            DataArgs::CsvFile(file_args(counts)),
        ],
        None,
        None,
    )
    .await
    .unwrap();
    let first = sequence
        .next_graph()
        .unwrap()
        .nodes
        .values()
        .next()
        .unwrap()
        .request
        .clone();
    assert_eq!(first.text.as_deref(), Some("one"));
    assert_eq!(first.output_metrics.text_tokens, Some(4));
    let second = sequence
        .next_graph()
        .unwrap()
        .nodes
        .values()
        .next()
        .unwrap()
        .request
        .clone();
    assert_eq!(second.text.as_deref(), Some("two"));
    assert!(sequence.next_graph().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Positive `samples` cycles that many graphs and errors when the table is shorter.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn samples_cycles_and_rejects_a_short_table() {
    let dir = temp_dir("samples");
    let path = dir.join("rows.csv");
    std::fs::write(&path, "prompt\na\nb\n").unwrap();
    let loader = guidellm_config::DataLoaderArgs::Pytorch {
        samples: 1,
        shuffle: false,
        num_workers: 1,
        prefetch_factor: 4096,
        min_prefetch: (),
        buffer_turns: 1024,
    };
    let mut sequence = load_finite_dataset(
        &[DataArgs::CsvFile(file_args(path.clone()))],
        None,
        Some(&loader),
    )
    .await
    .unwrap();
    assert_eq!(
        sequence
            .next_graph()
            .unwrap()
            .nodes
            .values()
            .next()
            .unwrap()
            .request
            .text
            .as_deref(),
        Some("a")
    );
    assert_eq!(
        sequence
            .next_graph()
            .unwrap()
            .nodes
            .values()
            .next()
            .unwrap()
            .request
            .text
            .as_deref(),
        Some("a")
    );
    let short = guidellm_config::DataLoaderArgs::Pytorch {
        samples: 5,
        shuffle: false,
        num_workers: 1,
        prefetch_factor: 4096,
        min_prefetch: (),
        buffer_turns: 1024,
    };
    let err = load_finite_dataset(&[DataArgs::CsvFile(file_args(path))], None, Some(&short))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("5"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Arrow IPC rows use the same prompt binding as CSV.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn arrow_file_reads_prompt_column() {
    use std::sync::Arc;

    use arrow::array::StringArray;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::ipc::writer::FileWriter;

    let dir = temp_dir("arrow");
    let path = dir.join("rows.arrow");
    let batch = arrow::record_batch::RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "prompt",
            DataType::Utf8,
            false,
        )])),
        vec![Arc::new(StringArray::from(vec!["arrow-prompt"]))],
    )
    .unwrap();
    let file = std::fs::File::create(&path).unwrap();
    let mut writer = FileWriter::try_new(file, &batch.schema()).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let mut sequence = load_finite_dataset(&[DataArgs::ArrowFile(file_args(path))], None, None)
        .await
        .unwrap();
    assert_eq!(
        sequence
            .next_graph()
            .unwrap()
            .nodes
            .values()
            .next()
            .unwrap()
            .request
            .text
            .as_deref(),
        Some("arrow-prompt")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A tar shard's `.txt` member is the prompt, without field binding.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn tar_txt_member_is_the_prompt() {
    let dir = temp_dir("tar");
    let path = dir.join("samples.tar");
    let file = std::fs::File::create(&path).unwrap();
    let mut builder = tar::Builder::new(file);
    let mut header = tar::Header::new_gnu();
    let body = b"from-tar";
    header.set_size(body.len() as u64);
    header.set_cksum();
    builder
        .append_data(&mut header, "000001.txt", &body[..])
        .unwrap();
    builder.finish().unwrap();
    let mut sequence = load_finite_dataset(&[DataArgs::TarFile(file_args(path))], None, None)
        .await
        .unwrap();
    assert_eq!(
        sequence
            .next_graph()
            .unwrap()
            .nodes
            .values()
            .next()
            .unwrap()
            .request
            .text
            .as_deref(),
        Some("from-tar")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// SQLite reads the SQL result, including a percent-encoded path.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
async fn sqlite_reads_encoded_path_and_rejects_other_schemes() {
    let dir = temp_dir("sqlite");
    let db_path = dir.join("sample #1.db");
    {
        let connection = rusqlite::Connection::open(&db_path).unwrap();
        connection
            .execute("CREATE TABLE samples (text TEXT)", [])
            .unwrap();
        connection
            .execute("INSERT INTO samples (text) VALUES ('hello')", [])
            .unwrap();
        connection
            .execute("INSERT INTO samples (text) VALUES ('world')", [])
            .unwrap();
    }
    let mut encoded = String::new();
    for byte in db_path.to_string_lossy().as_bytes() {
        match *byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'/' | b'.' | b'_' | b'-' => {
                encoded.push(*byte as char);
            }
            _ => encoded.push_str(&format!("%{byte:02X}")),
        }
    }
    let mut load_kwargs = Map::new();
    load_kwargs.insert("sql".into(), json!("SELECT * FROM samples"));
    let mut sequence = load_finite_dataset(
        &[DataArgs::DbFile(DbFileDataArgs {
            uri: format!("sqlite:///{encoded}"),
            load_kwargs,
        })],
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        sequence
            .next_graph()
            .unwrap()
            .nodes
            .values()
            .next()
            .unwrap()
            .request
            .text
            .as_deref(),
        Some("hello")
    );
    assert_eq!(
        sequence
            .next_graph()
            .unwrap()
            .nodes
            .values()
            .next()
            .unwrap()
            .request
            .text
            .as_deref(),
        Some("world")
    );

    let postgres = load_finite_dataset(
        &[DataArgs::DbFile(DbFileDataArgs {
            uri: "postgresql://localhost/prompts".into(),
            load_kwargs: Map::new(),
        })],
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(postgres.to_string().contains("only 'sqlite' is supported"));

    let host = load_finite_dataset(
        &[DataArgs::DbFile(DbFileDataArgs {
            uri: "sqlite://localhost/prompts.db".into(),
            load_kwargs: Map::new(),
        })],
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(host.to_string().contains("must not include a host"));
    let _ = std::fs::remove_dir_all(&dir);
}
