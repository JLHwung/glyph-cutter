//! Read a transcription's line boxes from JSON or JSONL.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::schema::{Line, Rect};

/// One transcribed line, before it is matched to a page.
#[derive(Clone, Debug)]
pub struct Record {
    pub source: Option<String>,
    pub file: Option<String>,
    pub page: Option<u64>,
    pub rect: Rect,
    pub text: String,
    pub vertical: bool,
}

/// Every line record of a `.json` array or a `.jsonl` file.
///
/// The transcription-alignment mode requires text. The typeset line-strip cutter needs only boxes, so
/// `require_text = false` accepts records with no `text` field.
pub fn load(path: &Path, require_text: bool) -> Result<Vec<Record>> {
    let name = path.display();
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {name}"))?;
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let jsonl = path.extension().is_some_and(|suffix| suffix.eq_ignore_ascii_case("jsonl"));
    let rows: Vec<Value> = if jsonl {
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()
            .with_context(|| format!("{name}"))?
    } else {
        let mut document: Value = serde_json::from_str(&text).with_context(|| format!("{name}"))?;
        let list = if document.is_object() { document["lines"].take() } else { document };
        match list {
            Value::Array(rows) => rows,
            _ => bail!("{name}: expected a list of lines, or an object with a 'lines' list"),
        }
    };
    rows.iter()
        .enumerate()
        .map(|(index, row)| record(row, require_text).with_context(|| format!("{name}:{}", index + 1)))
        .collect()
}

fn record(row: &Value, require_text: bool) -> Result<Record> {
    let Value::Object(row) = row else {
        bail!("expected an object");
    };
    let sides: Option<Vec<f64>> =
        row.get("box").and_then(Value::as_array).and_then(|sides| sides.iter().map(Value::as_f64).collect());
    let Some(&[x, y, w, h]) = sides.as_deref() else {
        bail!("box must be [x, y, w, h]");
    };
    let text = match row.get("text") {
        None => "",
        Some(Value::String(text)) => text,
        Some(_) => bail!("text must be a non-empty string"),
    };
    if require_text && text.is_empty() {
        bail!("text must be a non-empty string");
    }
    let page = match row.get("page") {
        None | Some(Value::Null) => None,
        Some(page) => match page.as_u64() {
            Some(page) if page >= 1 => Some(page),
            _ => bail!("page must be a positive integer"),
        },
    };
    let name = |key: &str| match row.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => bail!("{key} must be a string"),
    };
    Ok(Record {
        source: name("source")?,
        file: name("file")?,
        page,
        rect: Rect::new(x, y, w, h),
        text: text.to_owned(),
        vertical: row.get("vertical").is_none_or(truthy),
    })
}

/// Python's `bool(value)`.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// The records that belong to one page, in file order.
///
/// A record names its page by file, by source, or by page number alone. A record with no locator belongs
/// to no page, so a transcript for several books cannot put its lines on all of them.
pub fn for_page(records: &[Record], source: &Path, source_id: &str, page: usize) -> Vec<Line> {
    let whole = source.to_string_lossy();
    let name = source.file_name().map(|name| name.to_string_lossy()).unwrap_or_default();
    records
        .iter()
        .filter(|record| {
            let here = if let Some(file) = &record.file {
                Path::new(file).file_name().is_some_and(|own| own.to_string_lossy() == name) || *file == whole
            } else if let Some(given) = &record.source {
                given == source_id || *given == name || *given == whole
            } else {
                record.page.is_some()
            };
            here && record.page.is_none_or(|own| own == page as u64)
        })
        .enumerate()
        .map(|(index, record)| Line {
            id: format!("{source_id}:{page}:{}", index + 1),
            text: record.text.clone(),
            vertical: record.vertical,
            rect: Some(record.rect),
            seq: index + 1,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(name: &str, text: &str, require_text: bool) -> Result<Vec<Record>> {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join(name);
        std::fs::write(&path, text).unwrap();
        load(&path, require_text)
    }

    #[test]
    fn reads_jsonl_and_json() {
        let row = r#"{"source": "book.pdf", "page": 3, "box": [1, 2, 3.5, 4], "text": "東"}"#;
        for (name, text) in [
            ("a.jsonl", format!("{row}\n\n")),
            ("a.json", format!("[{row}]")),
            ("b.json", format!(r#"{{"lines": [{row}]}}"#)),
        ] {
            let records = read(name, &text, true).unwrap();
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].rect, Rect::new(1.0, 2.0, 3.5, 4.0));
            assert!(records[0].vertical);
        }
        assert!(read("a.jsonl", " \n", true).unwrap().is_empty());
    }

    #[test]
    fn refuses_what_the_python_reader_refuses() {
        for row in [
            r#"[1]"#,
            r#"{"box": [1, 2, 3], "text": "a"}"#,
            r#"{"box": [1, 2, 3, 4]}"#,
            r#"{"box": [1, 2, 3, 4], "text": "a", "page": 0}"#,
            r#"{"box": [1, 2, 3, 4], "text": "a", "page": 1.0}"#,
        ] {
            assert!(read("a.jsonl", row, true).is_err(), "{row}");
        }
        assert!(read("a.json", r#"{"rows": []}"#, true).is_err());
        assert!(read("a.jsonl", r#"{"box": [1, 2, 3, 4]}"#, false).is_ok());
    }

    #[test]
    fn a_record_finds_its_page() {
        let rows = r#"{"file": "x/page-01.jpg", "box": [0,0,1,1], "text": "a"}
{"source": "page-01", "page": 1, "box": [0,0,1,1], "text": "b", "vertical": false}
{"page": 1, "box": [0,0,1,1], "text": "c"}
{"page": 2, "box": [0,0,1,1], "text": "d"}
{"box": [0,0,1,1], "text": "e"}"#;
        let records = read("a.jsonl", rows, true).unwrap();
        let lines = for_page(&records, Path::new("scans/page-01.jpg"), "page-01", 1);
        let texts: Vec<_> = lines.iter().map(|line| line.text.as_str()).collect();
        assert_eq!(texts, ["a", "b", "c"]);
        assert_eq!(lines[1].id, "page-01:1:2");
        assert!(!lines[1].vertical);
    }
}
