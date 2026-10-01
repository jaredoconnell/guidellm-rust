//! File and database data configuration.
//!
//! ## WRITTEN BY AI ##

use guidellm_config::BenchmarkArgs;

fn scenario(data: &str, mapper: Option<&str>) -> BenchmarkArgs {
    let mapper = mapper
        .map(|value| format!(",\"data_column_mapper\":{value}"))
        .unwrap_or_default();
    let raw = format!(
        r#"{{
            "backend": {{"kind":"openai_http","target":"http://localhost:8000","validate_backend":false}},
            "profile": {{"kind":"synchronous"}},
            "data": [{data}]
            {mapper}
        }}"#
    );
    serde_json::from_str(&raw).unwrap()
}

/// `db_file` keeps a SQL URI, and a CSV file kind parses as columnar data.
///
/// ## WRITTEN BY AI ##
#[test]
fn db_uri_and_csv_kind_parse() {
    let db = scenario(r#"{"kind":"db_file","uri":"sqlite:///prompts.db"}"#, None);
    match &db.data[0] {
        guidellm_config::DataArgs::DbFile(file) => {
            assert_eq!(file.uri, "sqlite:///prompts.db");
        }
        other => panic!("expected db_file, got {other:?}"),
    }
    assert!(db.validate().is_ok());

    let csv = scenario(r#"{"kind":"csv_file","path":"rows.csv"}"#, None);
    assert!(csv.data[0].is_columnar());
    assert!(csv.validate().is_ok());
}

/// Field mapping on synthetic, trace, or tar data is rejected.
///
/// ## WRITTEN BY AI ##
#[test]
fn field_mapping_refuses_non_columnar_data() {
    let mapper =
        r#"{"kind":"generative_column_mapper","column_mappings":{"text_column":"prompt"}}"#;
    for data in [
        r#"{"kind":"synthetic_text","prompt_tokens":1}"#,
        r#"{"kind":"trace_synthetic","source":{"kind":"json_file","path":"trace.jsonl"}}"#,
        r#"{"kind":"tar_file","path":"samples.tar"}"#,
    ] {
        let args = scenario(data, Some(mapper));
        let err = args.validate().unwrap_err();
        assert!(
            err.contains("columnar"),
            "expected columnar refusal for {data}, got {err}"
        );
    }
}

/// A columnar source cannot be combined with synthetic data.
///
/// ## WRITTEN BY AI ##
#[test]
fn mixed_columnar_and_synthetic_is_rejected() {
    let raw = r#"{
        "backend": {"kind":"openai_http","target":"http://localhost:8000","validate_backend":false},
        "profile": {"kind":"synchronous"},
        "data": [
            {"kind":"csv_file","path":"rows.csv"},
            {"kind":"synthetic_text","prompt_tokens":1}
        ]
    }"#;
    let args: BenchmarkArgs = serde_json::from_str(raw).unwrap();
    assert!(args.validate().unwrap_err().contains("mix"));
}
