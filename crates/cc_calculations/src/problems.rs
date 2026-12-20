use std::collections::HashMap;

use anyhow::{
    Context,
    Result,
};
use hilbert_space::faer::MatRef;
use jsonschema::error::ValidationErrorKind;
use schemars::{
    JsonSchema,
    Schema,
    SchemaGenerator,
};
use serde::Deserialize;
use serde_json::Value;

use crate::InputData;
use crate::calculations::DynCalc;
use cc_system::hamiltonian_spec::HamiltonianSpec;
use cc_system::parameters::Parameters;

#[derive(Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProblemInput {
    pub problem_name: Box<str>,
    pub basis_recipe: Value,
    pub parameters: Value,
    pub calculation: Box<str>,
    pub calculation_parameters: Value,

    pub worker: usize,
    pub workers: usize,
}

#[derive(Clone)]
pub struct TypedProblemInput<B: InputData, P: InputData, I: InputData> {
    pub(crate) basis_recipe: B,
    pub(crate) parameters: P,
    pub(crate) calc_parameters: I,

    pub(crate) worker: usize,
    pub(crate) workers: usize,
}

pub trait DynProblem {
    fn name(&self) -> &str;
    fn schema(&self) -> Schema;
    fn run(&self, problem_input: ProblemInput) -> Result<()>;
}

impl<P: Problem> DynProblem for P {
    fn name(&self) -> &str {
        P::NAME
    }

    fn schema(&self) -> Schema {
        problem_schema::<P::BasisRecipe, P::Params>(P::NAME, P::DESCRIPTION, |generator| {
            (self.calculations().iter())
                .map(|(key, value)| (key.clone(), value.subschema(generator)))
                .collect()
        })
    }

    fn run(&self, problem_input: ProblemInput) -> Result<()> {
        let map = self.calculations();
        let (calculation, input) = parse_input::<P::BasisRecipe, P::Params>(problem_input)?;

        let calculation = map
            .get(&calculation)
            .ok_or_else(|| unknown_calculation(&calculation, map.keys()))?;
        validate_calc_parameters(&calculation.schema(), &input.calc_parameters)?;

        calculation.run(input, self)
    }
}

/// Returns the JSON schema of the input of the problem `problem_name` with basis recipe `B`,
/// parameters `P`, and the calculations named and described by `calc_subschemas`.
pub(crate) fn problem_schema<B: JsonSchema, P: JsonSchema>(
    problem_name: &str,
    description: &str,
    calc_subschemas: impl FnOnce(&mut SchemaGenerator) -> Vec<(Box<str>, Schema)>,
) -> Schema {
    let mut schema_generator = schemars::SchemaGenerator::default();
    let basis = schema_generator.subschema_for::<B>();
    let params = schema_generator.subschema_for::<P>();

    let calcs = calc_subschemas(&mut schema_generator);

    let calc_names: Vec<&str> = calcs.iter().map(|(s, _)| s.as_ref()).collect();
    let calc_if_statements: Vec<Value> = calcs
        .iter()
        .map(|(s, x)| {
            serde_json::json!({
                "if": {
                    "properties": { "calculation": { "const": s.as_ref() } }
                },
                "then": {
                    "properties": {
                        "calculation_parameters": x
                    }
                }
            })
        })
        .collect();

    let mut schema = schema_generator.into_root_schema_for::<ProblemInput>();
    let object = schema.ensure_object();

    object.insert("title".into(), Value::String(problem_name.into()));
    object.insert("description".into(), Value::String(description.into()));
    object.insert("type".into(), "object".into());
    object.insert(
        "properties".into(),
        serde_json::json!({
            "problem_name": {
                "description": description,
                "const": problem_name
            },
            "basis_recipe": basis,
            "parameters": params,
            "calculation": {
                "type": "string",
                "enum": calc_names
            },
            "calculation_parameters": {
                "type": "object"
            },
        }),
    );
    object.insert(
        "required".into(),
        serde_json::json!([
            "problem_name",
            "basis_recipe",
            "parameters",
            "calculation",
            "calculation_parameters"
        ]),
    );
    object.insert("allOf".into(), Value::Array(calc_if_statements));
    object.insert("additionalProperties".into(), Value::Bool(true));

    schema
}

/// Validates the basis recipe and the parameters of `problem_input` against the schemas of `B`
/// and `P` and deserializes them; returns the name of the requested calculation and the typed
/// input with the calculation parameters still as JSON.
pub(crate) fn parse_input<B: InputData, P: InputData>(
    problem_input: ProblemInput,
) -> Result<(Box<str>, TypedProblemInput<B, P, Value>)> {
    let basis_schema = schemars::schema_for!(B);
    let parameters_schema = schemars::schema_for!(P);

    schema_validate(basis_schema.as_value(), &problem_input.basis_recipe).context("basis_recipe validation error")?;
    schema_validate(parameters_schema.as_value(), &problem_input.parameters).context("parameters validation error")?;

    let input = TypedProblemInput {
        basis_recipe: serde_json::from_value(problem_input.basis_recipe).context("basis_recipe validation error")?,
        parameters: serde_json::from_value(problem_input.parameters).context("parameters validation error")?,
        calc_parameters: problem_input.calculation_parameters,
        worker: problem_input.worker,
        workers: problem_input.workers,
    };

    Ok((problem_input.calculation, input))
}

/// Validates the calculation parameters `value` against the calculation's schema.
pub(crate) fn validate_calc_parameters(schema: &Schema, value: &Value) -> Result<()> {
    schema_validate(schema.as_value(), value).context("calculation_parameters validation error")
}

/// Returns the error for a request of the calculation `name`, listing the available `names`.
pub(crate) fn unknown_calculation<'a>(name: &str, names: impl Iterator<Item = &'a Box<str>>) -> anyhow::Error {
    let mut names: Vec<&Box<str>> = names.collect();
    names.sort();

    anyhow::anyhow!("Did not find calculation {name}, available calculations are {names:?}")
}

pub trait Problem: Sync + Send {
    type BasisRecipe: InputData;
    type Params: Parameters + InputData;

    const NAME: &str;
    const DESCRIPTION: &str;

    fn build(basis_recipe: &Self::BasisRecipe, params: &Self::Params) -> HamiltonianSpec;
    fn calculations(&self) -> &HashMap<Box<str>, Box<dyn DynCalc<Self>>>;
}

pub fn mat_as_nested_vec<T: Copy>(mat: MatRef<T>) -> Vec<Vec<T>> {
    let mut vec = vec![vec![]; mat.nrows()];
    for (i, row) in mat.row_iter().enumerate() {
        vec[i] = row.iter().copied().collect();
    }
    vec
}

fn schema_validate(schema: &Value, value: &Value) -> Result<()> {
    let validator = jsonschema::validator_for(schema).context("Invalid schema")?;

    let mut errors = Vec::new();
    for err in validator.iter_errors(value) {
        push_error(&err, &mut errors);
    }

    if !errors.is_empty() {
        anyhow::bail!(ValidationErrors(errors))
    }

    Ok(())
}

#[derive(Debug)]
pub struct ValidationError {
    /// JSON path in the input, e.g. `shape.radius`.
    pub path: String,
    /// Readable error message for that path.
    pub message: String,
}

#[derive(Debug)]
pub struct ValidationErrors(Vec<ValidationError>);

impl std::fmt::Display for ValidationErrors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Input has {} problem(s):", self.0.len())?;
        for p in self.0.iter() {
            writeln!(f, "at `{}`: {}", p.path, p.message)?;
        }

        Ok(())
    }
}

impl std::error::Error for ValidationErrors {}

fn push_error(err: &jsonschema::ValidationError<'_>, out: &mut Vec<ValidationError>) {
    let path = path_of(err);

    match &err.kind() {
        // todo! enums with fields have cryptic
        // error context, for now pass the validation
        // and let serde_json throw an error on them.
        ValidationErrorKind::OneOfNotValid { context: _ } | ValidationErrorKind::AnyOf { context: _ } => {}
        ValidationErrorKind::Enum { options } => {
            let array = options.as_array().expect("Enum options must be a JSON array");

            let total_count = array.len();

            if total_count == 0 {
                out.push(ValidationError {
                    path,
                    message: format!(r#"Empty "enum" does not allow {}"#, err.instance()),
                });
            } else {
                let mut f = format!("{}", array[0]);
                for v in array.iter().skip(1) {
                    f.push_str(&format!(", {}", v));
                }

                out.push(ValidationError {
                    path,
                    message: format!("{} is not one of allowed variants: {}", err.instance(), f),
                });
            }
        }
        _ => {
            out.push(ValidationError {
                path,
                message: err.to_string(),
            });
        }
    }
}

/// Human-friendly location of a validation error, e.g. `shape.radius`.
fn path_of(err: &jsonschema::ValidationError<'_>) -> String {
    let pointer = err.instance_path().to_string(); // JSON pointer: /shape/radius
    if pointer.is_empty() {
        return "(root)".to_string();
    }
    pointer
        .trim_start_matches('/')
        .split('/')
        .map(|seg| {
            // decode JSON pointer escapes (~1 -> /, ~0 -> ~) and show array indices
            seg.replace("~1", "/").replace("~0", "~")
        })
        .collect::<Vec<_>>()
        .join(".")
}
