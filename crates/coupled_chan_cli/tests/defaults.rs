//! Inputs merged from several files with `defaults`.

use std::fs;
use std::path::{
    Path,
    PathBuf,
};

use coupled_chan_cli::merge::merge_files;
use coupled_chan_cli::problem::{
    into_problem_input,
    read_files,
};
use serde_json::{
    Value,
    json,
};

/// Writes `files`, given by their paths and contents, to an empty directory for the test `name` and
/// returns the directory.
fn write_files(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("defaults").join(name);
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    for (path, content) in files {
        let path = dir.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
    }

    dir
}

/// Returns `input` merged with its `defaults`, without a schema.
fn load_input(input: &Path) -> Value {
    Value::Object(merge_files(read_files(input).unwrap(), &Value::Null))
}

/// Returns the message of the error of loading `input`, with its causes.
fn load_error(input: &Path) -> String {
    format!("{:#}", read_files(input).unwrap_err())
}

#[test]
fn test_later_defaults_override() {
    let dir = write_files(
        "later",
        &[
            ("input.json5", "{ defaults: ['first.toml', 'second.json'], p: { c: 3 } }"),
            ("first.toml", "[p]\na = 1\nb = 1\nc = 1\nlist = [1, 2]"),
            ("second.json", r#"{ "p": { "b": 2, "c": 2, "list": [3] } } // comment"#),
        ],
    );

    assert_eq!(
        load_input(&dir.join("input.json5")),
        json!({ "p": { "a": 1, "b": 2, "c": 3, "list": [3] } })
    );
}

/// Regression: `defaults` of a file listed in `defaults` were dropped without a message.
#[test]
fn test_nested_defaults() {
    let dir = write_files(
        "nested",
        &[
            ("input.json5", "{ defaults: 'shared/middle.json5', c: 3 }"),
            ("shared/middle.json5", "{ defaults: 'base.json5', b: 2, c: 2 }"),
            ("shared/base.json5", "{ a: 1, b: 1, c: 1 }"),
        ],
    );

    assert_eq!(load_input(&dir.join("input.json5")), json!({ "a": 1, "b": 2, "c": 3 }));
}

/// A file listed twice is not circular, and the later one of the `defaults` overrides the earlier
/// one also with the values of the shared file.
#[test]
fn test_shared_defaults() {
    let dir = write_files(
        "shared",
        &[
            ("input.json5", "{ defaults: ['first.json5', 'second.json5'] }"),
            ("first.json5", "{ defaults: 'base.json5', a: 1, b: 1 }"),
            ("second.json5", "{ defaults: 'base.json5', b: 2 }"),
            ("base.json5", "{ a: 0, b: 0 }"),
        ],
    );

    assert_eq!(load_input(&dir.join("input.json5")), json!({ "a": 0, "b": 2 }));
}

#[test]
fn test_circular_defaults() {
    let dir = write_files(
        "circular",
        &[
            ("input.json5", "{ defaults: 'a.json5' }"),
            ("a.json5", "{ defaults: ['other.json5', 'b.json5'] }"),
            ("b.json5", "{ defaults: '../circular/a.json5' }"),
            ("other.json5", "{}"),
            ("self.json5", "{ defaults: 'self.json5' }"),
        ],
    );
    let path = |name: &str| dir.join(name).canonicalize().unwrap().display().to_string();

    let [a, b, own] = ["a.json5", "b.json5", "self.json5"].map(path);
    assert_eq!(
        load_error(&dir.join("input.json5")),
        format!("circular defaults: {a} -> {b} -> {a}")
    );
    assert_eq!(
        load_error(&dir.join("self.json5")),
        format!("circular defaults: {own} -> {own}")
    );
}

/// Regression: files that could not be read or parsed stopped the program with a panic.
#[test]
fn test_invalid_files() {
    let dir = write_files(
        "invalid",
        &[
            ("missing.json5", "{ defaults: 'none.json5' }"),
            ("syntax.json5", "{ a: }"),
            ("array.json5", "[1]"),
            ("defaults.json5", "{ defaults: ['array.json5', 1] }"),
            ("extension.yaml", "a: 1"),
            ("no_extension", "{}"),
        ],
    );

    for (file, message) in [
        ("missing.json5", "none.json5"),
        ("syntax.json5", "could not parse"),
        ("array.json5", "should be an object"),
        ("defaults.json5", "defaults should be a path or an array of paths"),
        ("extension.yaml", "should have extension"),
        ("no_extension", "should have extension"),
    ] {
        let error = load_error(&dir.join(file));
        assert!(error.contains(message), "{file}: {error}");
    }
}

#[test]
fn test_problem_input_fields() {
    let with_field = |key: &str, value: Value| {
        let mut input = json!({
            "problem_name": "problem",
            "basis_recipe": {},
            "parameters": {},
            "calculation": "levels",
            "calculation_parameters": {},
        });
        input[key] = value;

        into_problem_input(input.as_object().unwrap().clone(), 1, 2, false, true)
    };

    let input = with_field("$schema", "scheme.json".into()).unwrap();
    assert_eq!(
        (input.worker, input.workers, input.replace, input.resume),
        (1, 2, false, true)
    );

    for (key, message) in [("parameter", "unknown field `parameter`"), ("worker", "command line")] {
        let error = format!("{:#}", with_field(key, 0.into()).err().unwrap());
        assert!(error.contains(message), "{key}: {error}");
    }
}
