//! Problems and their calculations, and the JSON input that selects and runs them.

use std::collections::{
    BTreeMap,
    HashMap,
};

use anyhow::{
    Context,
    Result,
};
use cc_system::{
    GraphBuilder,
    Parameters,
    System,
};
use jsonschema::error::ValidationErrorKind;
use schemars::{
    JsonSchema,
    Schema,
    SchemaGenerator,
};
use serde::Deserialize;
use serde_json::Value;

use crate::InputData;
use crate::dependence::{
    Execution,
    Parallelism,
};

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

    /// Whether the results replace those of earlier runs in the same dataset, see
    /// [`DependenceCalc`](crate::dependence::DependenceCalc).
    pub replace: bool,
}

#[derive(Clone)]
pub struct TypedProblemInput<B: InputData, P: InputData, I: InputData> {
    pub(crate) basis_recipe: B,
    pub(crate) parameters: P,
    pub(crate) calc_parameters: I,
    /// The problem input as JSON, without the worker.
    pub(crate) source: Value,

    pub(crate) worker: usize,
    pub(crate) workers: usize,
    pub(crate) replace: bool,
}

impl<B: InputData, P: InputData, I: InputData> TypedProblemInput<B, P, I> {
    pub(crate) fn execution(&self, parallelism: Parallelism) -> Execution {
        Execution {
            parallelism,
            worker: self.worker,
            workers: self.workers,
        }
    }

    /// Returns the header of the part with the results: the problem input (`input`, JSON), the
    /// `worker` and number of `workers`, the version of this crate (`code_version`) and the `units`
    /// of all numbers outside `input`.
    pub(crate) fn header(&self) -> HashMap<String, String> {
        HashMap::from([
            ("input".into(), self.source.to_string()),
            ("worker".into(), self.worker.to_string()),
            ("workers".into(), self.workers.to_string()),
            ("code_version".into(), env!("CARGO_PKG_VERSION").into()),
            ("units".into(), "atomic".into()),
        ])
    }
}

/// The object-safe form of [`Problem`], with the input as JSON; implemented for every problem.
pub trait DynProblem {
    fn name(&self) -> &str;
    fn schema(&self) -> Schema;
    fn run(&self, problem_input: ProblemInput) -> Result<()>;
}

/// The input handles of a problem system: those of the basis recipe and those of the parameters.
#[derive(Clone, Copy, Debug)]
pub struct Inputs<B, P> {
    pub basis: B,
    pub params: P,
}

/// The input handles of the system of the problem `P`.
pub type ProblemInputs<P> =
    Inputs<<<P as Problem>::BasisRecipe as Parameters>::Inputs, <<P as Problem>::Params as Parameters>::Inputs>;

/// The calculations of the problem `P` by name.
pub type Calculations<P> = BTreeMap<Box<str>, Box<dyn DynCalc<P>>>;

/// A physical problem: a system built on a graph from a basis recipe and parameters, and the
/// calculations it offers.
pub trait Problem: Send + Sync + Sized + 'static {
    type BasisRecipe: InputData + Parameters;
    type Params: InputData + Parameters;

    const NAME: &str;
    const DESCRIPTION: &str;

    /// Checks the basis recipe and the parameters beyond their schemas, before any calculation.
    ///
    /// [`build`](Problem::build) may rely on these checks; modifiers must not be able to make the
    /// inputs invalid again.
    fn validate(_basis_recipe: &Self::BasisRecipe, _params: &Self::Params) -> Result<()> {
        Ok(())
    }

    /// Builds the system on `graph`, which holds the inputs `inputs` of the basis recipe and the
    /// parameters.
    fn build(graph: GraphBuilder, inputs: ProblemInputs<Self>) -> System<ProblemInputs<Self>>;

    /// Returns the calculations of the problem.
    fn calculations(&self) -> &Calculations<Self>;

    /// Returns the system with the inputs `basis_recipe` and `params`.
    fn system(basis_recipe: Self::BasisRecipe, params: Self::Params) -> System<ProblemInputs<Self>> {
        let mut graph = GraphBuilder::new();
        let inputs = Inputs {
            basis: basis_recipe.add_inputs(&mut graph),
            params: params.add_inputs(&mut graph),
        };

        Self::build(graph, inputs)
    }
}

/// A calculation of the problem `P` with input `Input`.
pub trait Calc<P: Problem>: Send + Sync {
    type Input: InputData;

    /// Returns the schema of the input, with shared definitions in `generator`.
    fn subschema(&self, generator: &mut SchemaGenerator) -> Schema {
        generator.subschema_for::<Self::Input>()
    }

    /// Returns the schema of the input.
    fn schema(&self) -> Schema {
        schemars::schema_for!(Self::Input)
    }

    /// Checks the input beyond its schema.
    fn validate_input(&self, _input: &Self::Input) -> Result<()> {
        Ok(())
    }

    /// Runs the calculation.
    fn run(&self, input: TypedProblemInput<P::BasisRecipe, P::Params, Self::Input>) -> Result<()>;
}

/// The object-safe form of [`Calc`], with the calculation input as JSON.
pub trait DynCalc<P: Problem>: Send + Sync {
    fn subschema(&self, generator: &mut SchemaGenerator) -> Schema;
    fn schema(&self) -> Schema;
    fn run(&self, input: TypedProblemInput<P::BasisRecipe, P::Params, Value>) -> Result<()>;
}

impl<P: Problem, C: Calc<P>> DynCalc<P> for C {
    fn subschema(&self, generator: &mut SchemaGenerator) -> Schema {
        Calc::subschema(self, generator)
    }

    fn schema(&self) -> Schema {
        Calc::schema(self)
    }

    fn run(&self, input: TypedProblemInput<P::BasisRecipe, P::Params, Value>) -> Result<()> {
        let calc_parameters: C::Input =
            serde_json::from_value(input.calc_parameters).context("calculation_parameters validation error")?;
        self.validate_input(&calc_parameters)
            .context("Validation error in calculation_parameters")?;

        Calc::run(
            self,
            TypedProblemInput {
                basis_recipe: input.basis_recipe,
                parameters: input.parameters,
                calc_parameters,
                source: input.source,
                worker: input.worker,
                workers: input.workers,
                replace: input.replace,
            },
        )
    }
}

impl<P: Problem> DynProblem for P {
    fn name(&self) -> &str {
        P::NAME
    }

    fn schema(&self) -> Schema {
        problem_schema::<P::BasisRecipe, P::Params>(P::NAME, P::DESCRIPTION, |generator| {
            (self.calculations().iter())
                .map(|(name, calc)| (name.clone(), calc.subschema(generator)))
                .collect()
        })
    }

    fn run(&self, problem_input: ProblemInput) -> Result<()> {
        let calculations = self.calculations();
        let (calculation, input) = parse_input::<P::BasisRecipe, P::Params>(problem_input)?;
        P::validate(&input.basis_recipe, &input.parameters).context("invalid problem input")?;

        let calculation = calculations
            .get(&calculation)
            .ok_or_else(|| unknown_calculation(&calculation, calculations.keys()))?;
        validate_calc_parameters(&calculation.schema(), &input.calc_parameters)?;

        calculation.run(input)
    }
}

/// Returns the JSON schema of the input of the problem `problem_name` with basis recipe `B`,
/// parameters `P`, and the calculations named and described by `calc_subschemas`.
fn problem_schema<B: JsonSchema, P: JsonSchema>(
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
fn parse_input<B: InputData, P: InputData>(
    problem_input: ProblemInput,
) -> Result<(Box<str>, TypedProblemInput<B, P, Value>)> {
    let basis_schema = schemars::schema_for!(B);
    let parameters_schema = schemars::schema_for!(P);

    schema_validate(basis_schema.as_value(), &problem_input.basis_recipe).context("basis_recipe validation error")?;
    schema_validate(parameters_schema.as_value(), &problem_input.parameters).context("parameters validation error")?;

    let source = serde_json::json!({
        "problem_name": problem_input.problem_name,
        "basis_recipe": problem_input.basis_recipe,
        "parameters": problem_input.parameters,
        "calculation": problem_input.calculation,
        "calculation_parameters": problem_input.calculation_parameters,
    });
    let input = TypedProblemInput {
        basis_recipe: serde_json::from_value(problem_input.basis_recipe).context("basis_recipe validation error")?,
        parameters: serde_json::from_value(problem_input.parameters).context("parameters validation error")?,
        calc_parameters: problem_input.calculation_parameters,
        source,
        worker: problem_input.worker,
        workers: problem_input.workers,
        replace: problem_input.replace,
    };

    Ok((problem_input.calculation, input))
}

/// Validates the calculation parameters `value` against the calculation's schema.
fn validate_calc_parameters(schema: &Schema, value: &Value) -> Result<()> {
    schema_validate(schema.as_value(), value).context("calculation_parameters validation error")
}

/// Returns the error for a request of the calculation `name`, listing the available `names`.
fn unknown_calculation<'a>(name: &str, names: impl Iterator<Item = &'a Box<str>>) -> anyhow::Error {
    let mut names: Vec<&Box<str>> = names.collect();
    names.sort();

    anyhow::anyhow!("Did not find calculation {name}, available calculations are {names:?}")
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
