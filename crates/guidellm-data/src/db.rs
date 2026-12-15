//! Database datasets. The config is a SQL URI plus `load_kwargs.sql`.
//! Only the `sqlite` scheme is implemented.

use std::path::PathBuf;

use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags};
use serde_json::{Map, Number, Value};

use crate::DataError;

/// One query against a database located by URI scheme.
trait SqlRows {
    fn query(&self, sql: &str) -> Result<Vec<Map<String, Value>>, DataError>;
}

struct SqliteDatabase {
    path: PathBuf,
}

impl SqlRows for SqliteDatabase {
    fn query(&self, sql: &str) -> Result<Vec<Map<String, Value>>, DataError> {
        // Datasets are inputs: never create, attach, or mutate the configured
        // database as a side effect of running a query.
        let connection = Connection::open_with_flags(
            &self.path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| DataError::Message(format!("sqlite {}: {e}", self.path.display())))?;
        let mut statement = connection
            .prepare(sql)
            .map_err(|e| DataError::Message(format!("sqlite query: {e}")))?;
        let columns: Vec<String> = statement
            .column_names()
            .into_iter()
            .map(str::to_string)
            .collect();
        let mut rows = statement
            .query([])
            .map_err(|e| DataError::Message(format!("sqlite query: {e}")))?;
        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|e| DataError::Message(format!("sqlite query: {e}")))?
        {
            let mut object = Map::new();
            for (index, name) in columns.iter().enumerate() {
                let value = row
                    .get_ref(index)
                    .map_err(|e| DataError::Message(format!("sqlite column '{name}': {e}")))?;
                object.insert(name.clone(), sqlite_to_json(value));
            }
            out.push(object);
        }
        Ok(out)
    }
}

fn sqlite_to_json(value: ValueRef<'_>) -> Value {
    match value {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(n) => Value::Number(n.into()),
        ValueRef::Real(n) => Number::from_f64(n)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        ValueRef::Text(bytes) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(bytes) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
    }
}

/// Open the driver named by the URI scheme and run `load_kwargs.sql`.
pub(crate) fn read_db_rows(
    uri: &str,
    load_kwargs: &Map<String, Value>,
) -> Result<Vec<Map<String, Value>>, DataError> {
    let database = open_database(uri)?;
    let sql = load_kwargs
        .get("sql")
        .and_then(Value::as_str)
        .filter(|sql| !sql.is_empty())
        .ok_or_else(|| DataError::Message("db_file load_kwargs.sql is required".into()))?;
    database.query(sql)
}

fn open_database(uri: &str) -> Result<Box<dyn SqlRows>, DataError> {
    let (scheme, rest) = uri.split_once(':').ok_or_else(|| {
        DataError::Message(format!(
            "Unsupported database URI scheme {uri:?}; only 'sqlite' is supported."
        ))
    })?;
    if !scheme.eq_ignore_ascii_case("sqlite") {
        return Err(DataError::Message(format!(
            "Unsupported database URI scheme {scheme:?}; only 'sqlite' is supported."
        )));
    }
    let path = sqlite_path(rest)?;
    Ok(Box::new(SqliteDatabase {
        path: PathBuf::from(path),
    }))
}

/// Match `urllib.parse` plus `unquote` and a single leading-slash strip.
///
/// `sqlite:///rel.db` is relative. `sqlite:////abs/db` is absolute.
/// A host (`sqlite://localhost/db`) is rejected.
fn sqlite_path(after_scheme: &str) -> Result<String, DataError> {
    let after_authority = after_scheme
        .strip_prefix("//")
        .ok_or_else(|| DataError::Message("SQLite database URI must include a path.".into()))?;
    let (host, path) = if let Some(path) = after_authority.strip_prefix('/') {
        ("", format!("/{path}"))
    } else if after_authority.is_empty() {
        ("", String::new())
    } else {
        match after_authority.split_once('/') {
            Some((host, path)) => (host, format!("/{path}")),
            None => (after_authority, String::new()),
        }
    };
    // Drop a query string. Python's URL path does not include it.
    let path = match path.split_once('?') {
        Some((path, _)) => path.to_string(),
        None => path,
    };
    if !host.is_empty() {
        return Err(DataError::Message(
            "SQLite database URIs must not include a host.".into(),
        ));
    }
    let decoded = percent_decode(&path)?;
    let stripped = decoded.strip_prefix('/').unwrap_or(&decoded);
    if stripped.is_empty() {
        return Err(DataError::Message(
            "SQLite database URI must include a path.".into(),
        ));
    }
    Ok(stripped.to_string())
}

fn percent_decode(input: &str) -> Result<String, DataError> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).ok();
            if let Some(hex) = hex {
                if let Ok(value) = u8::from_str_radix(hex, 16) {
                    out.push(value);
                    index += 3;
                    continue;
                }
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8(out).map_err(|e| DataError::Message(format!("invalid database URI: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Queries read the database without being able to mutate it.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn sqlite_queries_are_read_only() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path =
            std::env::temp_dir().join(format!("guidellm-db-{}-{stamp}.sqlite", std::process::id()));
        let _ = std::fs::remove_file(&path);
        {
            let connection = Connection::open(&path).expect("create temp db");
            connection
                .execute_batch("CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (1);")
                .expect("seed temp db");
        }

        let database = SqliteDatabase { path: path.clone() };
        let rows = database.query("SELECT x FROM t").expect("select");
        assert_eq!(rows[0]["x"], 1);
        assert!(
            database.query("INSERT INTO t VALUES (2)").is_err(),
            "read-only connection must reject writes"
        );

        let _ = std::fs::remove_file(&path);
    }
}
