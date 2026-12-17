//! Direct Arrow `RecordBatch` to JSON row conversion.
//!
//! The previous path serialized each batch through [`arrow_json::ArrayWriter`]
//! into a byte buffer, re-parsed it with `serde_json`, then cloned every row
//! object. This module walks the arrays directly, building one `Value` per
//! cell. Types without a direct mapping (temporal, decimal, dictionary, map,
//! ...) fall back to arrow-json's encoder so their output stays identical.

use arrow::array::{Array, AsArray};
use arrow::datatypes::{
    DataType, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type, UInt32Type,
    UInt64Type, UInt8Type,
};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;
use arrow_json::writer::{make_encoder, EncoderOptions, NullableEncoder};
use serde_json::{Map, Number, Value};

use crate::DataError;

/// Convert every row in `batch` to a JSON object, preserving Arrow-json's
/// default semantics: null object fields are omitted and non-finite floats
/// become `null`.
pub(crate) fn rows_from_batch(
    batch: &RecordBatch,
    label: &str,
) -> Result<Vec<Map<String, Value>>, DataError> {
    let fields = batch.schema_ref().fields();
    let options = EncoderOptions::default();
    let mut columns = Vec::with_capacity(fields.len());
    for (field, array) in fields.iter().zip(batch.columns()) {
        let column = Column::new(field, array.as_ref(), &options)
            .map_err(|error| DataError::Message(format!("{label}: {error}")))?;
        columns.push(column);
    }

    let mut rows = Vec::with_capacity(batch.num_rows());
    let mut scratch = Vec::new();
    for row_index in 0..batch.num_rows() {
        let mut row = Map::new();
        for (column_index, column) in columns.iter_mut().enumerate() {
            let array = batch.column(column_index).as_ref();
            match column {
                Column::Direct(kind) => {
                    if array.is_null(row_index) {
                        continue;
                    }
                    let value = value_at(kind, array, row_index);
                    row.insert(fields[column_index].name().clone(), value);
                }
                Column::Fallback(encoder) => {
                    if encoder.is_null(row_index) {
                        continue;
                    }
                    scratch.clear();
                    encoder.encode(row_index, &mut scratch);
                    let value: Value = serde_json::from_slice(&scratch)
                        .map_err(|error| DataError::Message(format!("{label}: {error}")))?;
                    row.insert(fields[column_index].name().clone(), value);
                }
            }
        }
        rows.push(row);
    }
    Ok(rows)
}

/// One prepared column: either a direct kind or arrow-json's encoder.
enum Column<'a> {
    Direct(ColumnKind),
    Fallback(NullableEncoder<'a>),
}

impl<'a> Column<'a> {
    fn new(
        field: &'a arrow::datatypes::FieldRef,
        array: &'a dyn Array,
        options: &'a EncoderOptions,
    ) -> Result<Self, ArrowError> {
        match kind_for(array.data_type()) {
            Some(kind) => Ok(Self::Direct(kind)),
            None => make_encoder(field, array, options).map(Self::Fallback),
        }
    }
}

/// Directly supported Arrow type shapes. Nested shapes store their children so
/// a batch only inspects the schema once.
enum ColumnKind {
    Null,
    Boolean,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float64,
    Utf8,
    LargeUtf8,
    Binary,
    LargeBinary,
    FixedBinary,
    List(Box<ColumnKind>),
    LargeList(Box<ColumnKind>),
    FixedList { child: Box<ColumnKind>, size: usize },
    Struct(Vec<(String, ColumnKind)>),
}

/// Map an Arrow type to a direct kind, or `None` when arrow-json should encode
/// it. Nested shapes are direct only when every child is direct.
fn kind_for(data_type: &DataType) -> Option<ColumnKind> {
    Some(match data_type {
        DataType::Null => ColumnKind::Null,
        DataType::Boolean => ColumnKind::Boolean,
        DataType::Int8 => ColumnKind::Int8,
        DataType::Int16 => ColumnKind::Int16,
        DataType::Int32 => ColumnKind::Int32,
        DataType::Int64 => ColumnKind::Int64,
        DataType::UInt8 => ColumnKind::UInt8,
        DataType::UInt16 => ColumnKind::UInt16,
        DataType::UInt32 => ColumnKind::UInt32,
        DataType::UInt64 => ColumnKind::UInt64,
        DataType::Float64 => ColumnKind::Float64,
        DataType::Utf8 => ColumnKind::Utf8,
        DataType::LargeUtf8 => ColumnKind::LargeUtf8,
        DataType::Binary => ColumnKind::Binary,
        DataType::LargeBinary => ColumnKind::LargeBinary,
        DataType::FixedSizeBinary(_) => ColumnKind::FixedBinary,
        DataType::List(field) => ColumnKind::List(Box::new(kind_for(field.data_type())?)),
        DataType::LargeList(field) => ColumnKind::LargeList(Box::new(kind_for(field.data_type())?)),
        DataType::FixedSizeList(field, size) => ColumnKind::FixedList {
            child: Box::new(kind_for(field.data_type())?),
            size: usize::try_from(*size).ok()?,
        },
        DataType::Struct(fields) => {
            let mut children = Vec::with_capacity(fields.len());
            for field in fields {
                children.push((field.name().clone(), kind_for(field.data_type())?));
            }
            ColumnKind::Struct(children)
        }
        // Float32 is deliberately absent: arrow-json writes its shortest
        // representation, which is not bit-identical to `f32 as f64`.
        _ => return None,
    })
}

/// Build one JSON value for a non-null cell.
fn value_at(kind: &ColumnKind, array: &dyn Array, index: usize) -> Value {
    match kind {
        ColumnKind::Null => Value::Null,
        ColumnKind::Boolean => Value::Bool(array.as_boolean().value(index)),
        ColumnKind::Int8 => Value::Number(array.as_primitive::<Int8Type>().value(index).into()),
        ColumnKind::Int16 => Value::Number(array.as_primitive::<Int16Type>().value(index).into()),
        ColumnKind::Int32 => Value::Number(array.as_primitive::<Int32Type>().value(index).into()),
        ColumnKind::Int64 => Value::Number(array.as_primitive::<Int64Type>().value(index).into()),
        ColumnKind::UInt8 => Value::Number(array.as_primitive::<UInt8Type>().value(index).into()),
        ColumnKind::UInt16 => Value::Number(array.as_primitive::<UInt16Type>().value(index).into()),
        ColumnKind::UInt32 => Value::Number(array.as_primitive::<UInt32Type>().value(index).into()),
        ColumnKind::UInt64 => Value::Number(array.as_primitive::<UInt64Type>().value(index).into()),
        ColumnKind::Float64 => {
            let value = array.as_primitive::<Float64Type>().value(index);
            Number::from_f64(value)
                .map(Value::Number)
                .unwrap_or(Value::Null)
        }
        ColumnKind::Utf8 => Value::String(array.as_string::<i32>().value(index).to_string()),
        ColumnKind::LargeUtf8 => Value::String(array.as_string::<i64>().value(index).to_string()),
        ColumnKind::Binary => Value::String(hex_string(array.as_binary::<i32>().value(index))),
        ColumnKind::LargeBinary => Value::String(hex_string(array.as_binary::<i64>().value(index))),
        ColumnKind::FixedBinary => {
            Value::String(hex_string(array.as_fixed_size_binary().value(index)))
        }
        ColumnKind::List(child) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let start = offsets[index] as usize;
            let end = offsets[index + 1] as usize;
            list_items(child, list.values().as_ref(), start, end)
        }
        ColumnKind::LargeList(child) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let start = offsets[index] as usize;
            let end = offsets[index + 1] as usize;
            list_items(child, list.values().as_ref(), start, end)
        }
        ColumnKind::FixedList { child, size } => {
            let list = array.as_fixed_size_list();
            let start = index * size;
            list_items(child, list.values().as_ref(), start, start + size)
        }
        ColumnKind::Struct(fields) => {
            let structure = array.as_struct();
            let mut object = Map::new();
            for (field_index, (name, child)) in fields.iter().enumerate() {
                let column = structure.column(field_index).as_ref();
                if column.is_null(index) {
                    continue;
                }
                object.insert(name.clone(), value_at(child, column, index));
            }
            Value::Object(object)
        }
    }
}

fn list_items(child: &ColumnKind, values: &dyn Array, start: usize, end: usize) -> Value {
    let mut items = Vec::with_capacity(end.saturating_sub(start));
    for index in start..end {
        if values.is_null(index) {
            items.push(Value::Null);
        } else {
            items.push(value_at(child, values, index));
        }
    }
    Value::Array(items)
}

/// Lower-case hex, matching arrow-json's binary encoder.
fn hex_string(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        BinaryArray, BooleanArray, Float64Array, Int64Array, ListArray, StringArray, StructArray,
        TimestampMillisecondArray,
    };
    use arrow::datatypes::{Field, Int64Type, Schema, TimeUnit};

    use super::*;

    fn reference_rows(batch: &RecordBatch) -> Vec<Map<String, Value>> {
        let mut buf = Vec::new();
        let mut writer = arrow_json::ArrayWriter::new(&mut buf);
        writer.write(batch).expect("arrow-json write");
        writer.finish().expect("arrow-json finish");
        let value: Value = serde_json::from_slice(&buf).expect("parse arrow-json output");
        value
            .as_array()
            .expect("row array")
            .iter()
            .map(|item| item.as_object().expect("row object").clone())
            .collect()
    }

    fn mixed_batch() -> RecordBatch {
        let lists = ListArray::from_iter_primitive::<Int64Type, _, _>(vec![
            Some(vec![Some(1), None]),
            None,
        ]);
        let structure = StructArray::from(vec![
            (
                Arc::new(Field::new("a", DataType::Int64, true)),
                Arc::new(Int64Array::from(vec![Some(1), None])) as arrow::array::ArrayRef,
            ),
            (
                Arc::new(Field::new("b", DataType::Utf8, true)),
                Arc::new(StringArray::from(vec![Some("x"), Some("y")])) as arrow::array::ArrayRef,
            ),
        ]);
        let schema = Schema::new(vec![
            Field::new("ints", DataType::Int64, true),
            Field::new("floats", DataType::Float64, true),
            Field::new("strings", DataType::Utf8, true),
            Field::new("bools", DataType::Boolean, true),
            Field::new("binary", DataType::Binary, true),
            Field::new("lists", lists.data_type().clone(), true),
            Field::new("nested", structure.data_type().clone(), true),
            Field::new(
                "times",
                DataType::Timestamp(TimeUnit::Millisecond, None),
                true,
            ),
        ]);
        RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Int64Array::from(vec![Some(10), None])),
                Arc::new(Float64Array::from(vec![1.5, f64::NAN])),
                Arc::new(StringArray::from(vec![Some("hello"), None])),
                Arc::new(BooleanArray::from(vec![true, false])),
                Arc::new(BinaryArray::from(vec![Some(&b"\x00\xff"[..]), None])),
                Arc::new(lists),
                Arc::new(structure),
                Arc::new(TimestampMillisecondArray::from(vec![
                    Some(1_700_000_000_000),
                    None,
                ])),
            ],
        )
        .expect("mixed batch")
    }

    /// Direct conversion matches the arrow-json byte round-trip exactly.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn direct_rows_match_arrow_json() {
        let batch = mixed_batch();
        let rows = rows_from_batch(&batch, "test").expect("direct rows");
        assert_eq!(rows, reference_rows(&batch));
    }

    /// Nulls are omitted, non-finite floats become null, binary is hex.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn direct_rows_preserve_arrow_json_semantics() {
        let rows = rows_from_batch(&mixed_batch(), "test").expect("direct rows");
        assert_eq!(rows.len(), 2);

        assert_eq!(rows[0]["ints"], 10);
        assert_eq!(rows[0]["binary"], "00ff");
        assert_eq!(rows[0]["lists"], serde_json::json!([1, null]));
        assert_eq!(rows[0]["nested"], serde_json::json!({"a": 1, "b": "x"}));

        assert!(!rows[1].contains_key("ints"), "null fields are omitted");
        assert!(!rows[1].contains_key("strings"), "null fields are omitted");
        assert!(!rows[1].contains_key("binary"), "null fields are omitted");
        assert!(!rows[1].contains_key("lists"), "null fields are omitted");
        assert_eq!(rows[1]["floats"], Value::Null, "NaN becomes null");
        assert_eq!(
            rows[1]["nested"],
            serde_json::json!({"b": "y"}),
            "null struct fields are omitted"
        );
    }
}
