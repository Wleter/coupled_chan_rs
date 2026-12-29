use std::path::PathBuf;

use anyhow::Result;
use cc_calculations::AvailableProblems;
use serde_json::Value;

/// Width of the lines of a written schema.
const LINE_WIDTH: usize = 125;

#[derive(clap::Args, Debug)]
pub struct SchemeArgs {
    /// name of the problem
    #[arg(short, long)]
    problem_name: Box<str>,

    /// path of the file to write the JSON schema to
    #[arg(short, long)]
    save_path: PathBuf,
}

impl SchemeArgs {
    pub fn generate_scheme(&self, problems: AvailableProblems) -> Result<()> {
        let scheme = problems.scheme_for(&self.problem_name)?;

        let mut path = std::env::current_dir()?;
        path.push(&self.save_path);

        std::fs::write(&path, format_json(&scheme, 0, 0) + "\n")?;

        Ok(())
    }
}

/// Returns `value` as JSON, with arrays and objects on one line if they fit in [`LINE_WIDTH`] and
/// with an item per line otherwise.
///
/// The first line follows `indent` spaces and `prefix` other characters, e.g. a key.
fn format_json(value: &Value, indent: usize, prefix: usize) -> String {
    let line = one_line(value);
    if indent + prefix + line.chars().count() < LINE_WIDTH {
        return line;
    }

    let inner = indent + 2;
    let (open, close, items): (_, _, Vec<String>) = match value {
        Value::Array(values) => ('[', ']', values.iter().map(|x| format_json(x, inner, 0)).collect()),
        Value::Object(object) => {
            let item = |(key, x): (&String, &Value)| {
                let key = Value::from(key.as_str()).to_string() + ": ";
                let x = format_json(x, inner, key.chars().count());

                key + &x
            };

            ('{', '}', object.iter().map(item).collect())
        }
        _ => return line,
    };
    let separator = format!(",\n{:inner$}", "");

    format!("{open}\n{:inner$}{}\n{:indent$}{close}", "", items.join(&separator), "")
}

/// Returns `value` as JSON on one line, with spaces between the items.
fn one_line(value: &Value) -> String {
    match value {
        Value::Array(values) => format!("[{}]", values.iter().map(one_line).collect::<Vec<_>>().join(", ")),
        Value::Object(object) if !object.is_empty() => {
            let items: Vec<_> = (object.iter())
                .map(|(key, x)| format!("{}: {}", Value::from(key.as_str()), one_line(x)))
                .collect();

            format!("{{ {} }}", items.join(", "))
        }
        _ => value.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn test_format_json() {
        assert_eq!(
            format_json(&json!({ "a": [1, "\"x\""], "b": {}, "c": [] }), 0, 0),
            r#"{ "a": [1, "\"x\""], "b": {}, "c": [] }"#
        );

        let long = "x".repeat(LINE_WIDTH);
        let value = json!({ "a": { "b": 1 }, "c": [[1, 2], { "d": long }] });
        let expected = format!(
            r#"{{
  "a": {{ "b": 1 }},
  "c": [
    [1, 2],
    {{
      "d": "{long}"
    }}
  ]
}}"#
        );
        assert_eq!(format_json(&value, 0, 0), expected);
        assert_eq!(serde_json::from_str::<Value>(&expected).unwrap(), value);
    }

    /// The longest line has `LINE_WIDTH` characters with the comma that can follow a value.
    #[test]
    fn test_format_json_width() {
        // the line `  "a": ["x.."]` in an object
        let lines = |length: usize| {
            format_json(&json!({ "a": ["x".repeat(length)], "b": 1 }), 0, 0)
                .lines()
                .count()
        };
        let longest = LINE_WIDTH - 1 - r#"  "a": [""]"#.len();

        assert_eq!(lines(longest), 4);
        assert_eq!(lines(longest + 1), 6);
    }
}
