//! JSON text as Python's `json.dumps` writes it, so a manifest reads the same from either tool.

use serde_json::Value;

/// `json.dumps(value, ensure_ascii=False)`.
pub fn dumps(value: &Value) -> String {
    let mut out = String::new();
    write(value, None, 0, &mut out);
    out
}

/// `json.dumps(value, ensure_ascii=False, indent=2)`.
pub fn dumps_indented(value: &Value) -> String {
    let mut out = String::new();
    write(value, Some(2), 0, &mut out);
    out
}

/// Python's `repr` of a float.
pub fn float(value: f64) -> String {
    if !value.is_finite() {
        return if value.is_nan() {
            "NaN"
        } else if value > 0.0 {
            "Infinity"
        } else {
            "-Infinity"
        }
        .into();
    }
    let shortest = format!("{value:e}");
    // Of two shortest forms equally near the value, Python takes the one that ends in an even digit, as
    // formatting to a set number of digits does.
    let decimals = shortest.split('e').next().map_or(0, |digits| digits.trim_start_matches('-').len());
    let even = format!("{value:.*e}", decimals.saturating_sub(2));
    let scientific = if even.parse() == Ok(value) { even } else { shortest };
    let (digits, exponent) = scientific.split_once('e').expect("exponent form");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    if value != 0.0 && !(-4..16).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{digits}e{sign}{:02}", exponent.abs());
    }
    let decimals = digits.split('.').nth(1).map_or(0, str::len) as i32 - exponent;
    let plain = format!("{value:.*}", decimals.max(0) as usize);
    if plain.contains('.') { plain } else { plain + ".0" }
}

fn write(value: &Value, indent: Option<usize>, depth: usize, out: &mut String) {
    match value {
        Value::Number(number) if number.is_f64() => out.push_str(&float(number.as_f64().unwrap_or(0.0))),
        Value::Array(items) => {
            let items = items.iter().map(|item| (None, item));
            container(('[', ']'), items, indent, depth, out);
        }
        Value::Object(map) => {
            let items = map.iter().map(|(key, item)| (Some(key), item));
            container(('{', '}'), items, indent, depth, out);
        }
        // Strings, integers, booleans and null are written alike by both.
        other => out.push_str(&other.to_string()),
    }
}

fn container<'a>(
    (open, close): (char, char),
    items: impl ExactSizeIterator<Item = (Option<&'a String>, &'a Value)>,
    indent: Option<usize>,
    depth: usize,
    out: &mut String,
) {
    out.push(open);
    let filled = items.len() > 0;
    let line = |depth: usize, out: &mut String| {
        if let Some(width) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', width * depth));
        }
    };
    for (index, (key, item)) in items.enumerate() {
        if index > 0 {
            out.push_str(if indent.is_some() { "," } else { ", " });
        }
        line(depth + 1, out);
        if let Some(key) = key {
            out.push_str(&Value::from(key.as_str()).to_string());
            out.push_str(": ");
        }
        write(item, indent, depth + 1, out);
    }
    if filled {
        line(depth, out);
    }
    out.push(close);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn floats_print_as_python_reprs() {
        let cases = [
            (0.94, "0.94"),
            (1.0, "1.0"),
            (0.0, "0.0"),
            (1e-6, "1e-06"),
            (0.0001, "0.0001"),
            (1.5e-7, "1.5e-07"),
            (1e16, "1e+16"),
            (123456789.25, "123456789.25"),
            (-0.0, "-0.0"),
            (1234567.0, "1234567.0"),
            (1236064951833174.0 + 0.25, "1236064951833174.2"),
            (203744540388312.0 + 0.625, "203744540388312.62"),
        ];
        for (value, text) in cases {
            assert_eq!(float(value), text);
        }
    }

    #[test]
    fn containers_print_as_python_dumps() {
        let value = json!({"text": "字\"\n", "box": [1, 2.0], "none": null, "empty": [], "yes": true});
        assert_eq!(
            dumps(&value),
            r#"{"text": "字\"\n", "box": [1, 2.0], "none": null, "empty": [], "yes": true}"#
        );
        assert_eq!(
            dumps_indented(&json!({"a": {"b": [1]}, "c": {}})),
            "{\n  \"a\": {\n    \"b\": [\n      1\n    ]\n  },\n  \"c\": {}\n}"
        );
    }
}
