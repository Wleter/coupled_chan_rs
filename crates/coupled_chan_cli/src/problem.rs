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

use crate::merge::merge_files;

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

    /// skip the points that already have results from the same input in the output directory, e.g.
    /// of an interrupted run, also if only some of the bound states of a point were calculated;
    /// points without any result that failed are calculated again
    #[arg(long, conflicts_with = "replace")]
    resume: bool,
}

impl ProblemArgs {
    pub fn run_problems(self, problems: AvailableProblems) -> Result<()> {
        let files = read_files(&self.input)?;
        let problem_name = (files.iter().rev())
            .find_map(|x| x.get("problem_name"))
            .and_then(Value::as_str)
            .context("the input should have the name of a problem as `problem_name`")?;
        let schema = problems.scheme_for(problem_name)?;
        let input = merge_files(files, &schema);

        problems.run(into_problem_input(
            input,
            self.worker,
            self.workers,
            self.replace,
            self.resume,
        )?)
    }
}

/// Returns the contents of the file `path` and of the files in its `defaults`, in the order in
/// which they override each other, for [`merge_files`].
///
/// The key `defaults` is a path or an array of paths, relative to the directory of the file that
/// lists them. A file comes after all of its `defaults`, which are in the order of the array, each
/// after `defaults` of its own. A file listed several times is repeated.
///
/// # Errors
///
/// Returns an error if a file cannot be read or parsed, is not an object, has `defaults` of
/// another form, or is among its own `defaults`, directly or through other files.
pub fn read_files(path: impl AsRef<Path>) -> Result<Vec<Map<String, Value>>> {
    let mut files = Vec::new();
    push_files(path.as_ref(), &mut Vec::new(), &mut files)?;

    Ok(files)
}

/// Adds the contents of the `defaults` of the file `path` and then of the file itself to `files`.
///
/// `parents` are the canonical paths of the files whose `defaults` led to this one, from the input
/// of the program on.
fn push_files(path: &Path, parents: &mut Vec<PathBuf>, files: &mut Vec<Map<String, Value>>) -> Result<()> {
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
    if let Some(defaults) = input.remove("defaults") {
        let defaults = default_paths(defaults).with_context(|| format!("invalid input in {}", path.display()))?;
        let directory = path.parent().unwrap_or(Path::new(""));

        parents.push(canonical);
        for default in defaults {
            push_files(&directory.join(default), parents, files)?;
        }
        parents.pop();
    }
    files.push(input);

    Ok(())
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

/// Returns the input of the problem in the merged `input` for the worker `worker` of `workers`. The
/// key `$schema`, which is only for editors, is ignored.
///
/// # Errors
///
/// Returns an error if `input` lacks a field of the input or has an unknown one. The worker,
/// `replace` and `resume` are not fields of the input, as they differ between runs of it.
pub fn into_problem_input(
    mut input: Map<String, Value>,
    worker: usize,
    workers: usize,
    replace: bool,
    resume: bool,
) -> Result<ProblemInput> {
    input.remove("$schema");

    let options = [
        ("worker", worker.into()),
        ("workers", workers.into()),
        ("replace", replace.into()),
        ("resume", resume.into()),
    ];
    for (key, value) in options {
        ensure!(
            input.insert(key.into(), value).is_none(),
            "`{key}` is an option of the command line, not a field of the input"
        );
    }

    serde_json::from_value(Value::Object(input)).context("invalid input")
}
