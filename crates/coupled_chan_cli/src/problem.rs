use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use cc_calculations::{
    AvailableProblems,
    ProblemInput,
};
use json_comments::StripComments;
use serde_json::{
    Map,
    Value,
};
use std::path::{
    Path,
    PathBuf,
};

#[derive(clap::Args, Debug)]
pub struct ProblemArgs {
    /// input file path (.json, .jsonc, .json5 or .toml); its key `defaults` lists files that it
    /// overrides
    #[arg(short, long)]
    input: PathBuf,

    /// total number of workers to divide in task
    #[arg(short('W'), long, default_value_t = 1)]
    workers: usize,

    /// worker number for task assignment
    #[arg(short('w'), long, default_value_t = 0)]
    worker: usize,

    /// remove the results of earlier runs from the output directory after a successful run, not
    /// available with more than one worker
    #[arg(short, long)]
    replace: bool,
}

impl ProblemArgs {
    pub fn run_problems(self, problems: AvailableProblems) -> Result<()> {
        let input = load_input(&self.input)?;

        problems.run(into_problem_input(input, self.worker, self.workers, self.replace)?)
    }
}

/// Returns the input in the file `path`, merged over the files that it lists as `defaults`.
///
/// The key `defaults` is a path or an array of paths, relative to the directory of the file that
/// lists them. Each of these files can have `defaults` of its own, which are merged first. Every
/// file is therefore merged as a whole:
///
/// - a file overrides everything from its own `defaults`,
/// - of the files in one `defaults`, a later one overrides the earlier ones, also with the values
///   that it takes from its own `defaults`.
///
/// Objects are merged key by key, any other value is replaced.
///
/// # Errors
///
/// Returns an error if a file cannot be read or parsed, is not an object, has `defaults` of
/// another form, or is among its own `defaults`, directly or through other files.
pub fn load_input(path: impl AsRef<Path>) -> Result<Value> {
    load_nested(path.as_ref(), &mut Vec::new()).map(Value::Object)
}

/// Returns the merged input in the file `path`, see [`load_input`].
///
/// `parents` are the canonical paths of the files whose `defaults` led to this one, from the input
/// of the program on.
fn load_nested(path: &Path, parents: &mut Vec<PathBuf>) -> Result<Map<String, Value>> {
    let canonical = path
        .canonicalize()
        .with_context(|| format!("could not find {}", path.display()))?;
    if let Some(start) = parents.iter().position(|x| *x == canonical) {
        let cycle: Vec<String> = parents[start..]
            .iter()
            .chain([&canonical])
            .map(|x| x.display().to_string())
            .collect();
        bail!("circular defaults: {}", cycle.join(" -> "));
    }

    let Value::Object(mut input) = parse_input(path)? else {
        bail!("input in {} should be an object", path.display());
    };
    let defaults = match input.remove("defaults") {
        Some(defaults) => default_paths(defaults).with_context(|| format!("invalid input in {}", path.display()))?,
        None => return Ok(input),
    };

    let directory = path.parent().unwrap_or(Path::new(""));
    let mut merged = Map::new();
    parents.push(canonical);
    for default in defaults {
        merge(&mut merged, load_nested(&directory.join(default), parents)?);
    }
    parents.pop();
    merge(&mut merged, input);

    Ok(merged)
}

/// Returns the paths in the value of the key `defaults`.
fn default_paths(defaults: Value) -> Result<Vec<PathBuf>> {
    match defaults {
        Value::String(path) => Ok(vec![path.into()]),
        defaults => serde_json::from_value(defaults).context("defaults should be a path or an array of paths"),
    }
}

/// Parses the file `path` in the format given by its extension, without merging its `defaults`.
///
/// # Errors
///
/// Returns an error if the file cannot be read or parsed, or its extension is none of `json`,
/// `jsonc`, `json5` and `toml`.
pub fn parse_input(path: impl AsRef<Path>) -> Result<Value> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).with_context(|| format!("could not read {}", path.display()))?;

    let parsed = match path.extension().and_then(|x| x.to_str()) {
        Some("toml") => toml::from_str(&text).map_err(anyhow::Error::from),
        Some("json" | "jsonc") => serde_json::from_reader(StripComments::new(text.as_bytes())).map_err(Into::into),
        Some("json5") => json5::from_str(&text).map_err(Into::into),
        _ => bail!("{} should have extension .json, .jsonc, .json5 or .toml", path.display()),
    };

    parsed.with_context(|| format!("could not parse {}", path.display()))
}

/// Merges `overrides` into `defaults`, key by key at every level of nested objects.
fn merge(defaults: &mut Map<String, Value>, overrides: Map<String, Value>) {
    for (key, value) in overrides {
        match (defaults.get_mut(&key), value) {
            (Some(Value::Object(default)), Value::Object(value)) => merge(default, value),
            (_, value) => {
                defaults.insert(key, value);
            }
        }
    }
}

/// Returns the input of the problem in `parsed`, as given by [`load_input`], for the worker
/// `worker` of `workers`. The key `$schema`, which is only for editors, is ignored.
///
/// # Errors
///
/// Returns an error if `parsed` lacks a field of the input or has an unknown one. The worker and
/// `replace` are not fields of the input, as they differ between runs of it.
pub fn into_problem_input(parsed: Value, worker: usize, workers: usize, replace: bool) -> Result<ProblemInput> {
    let Value::Object(mut input) = parsed else {
        bail!("input should be an object");
    };
    input.remove("$schema");

    let options = [
        ("worker", worker.into()),
        ("workers", workers.into()),
        ("replace", replace.into()),
    ];
    for (key, value) in options {
        ensure!(
            input.insert(key.into(), value).is_none(),
            "`{key}` is an option of the command line, not a field of the input"
        );
    }

    serde_json::from_value(Value::Object(input)).context("invalid input")
}
