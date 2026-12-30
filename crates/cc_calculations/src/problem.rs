//! Problems and their calculations, and the JSON input that selects and runs them.

use std::collections::{
    BTreeMap,
    HashMap,
    HashSet,
};

use anyhow::{
    Context,
    Result,
};
use cc_system::{
    GraphBuilder,
    NameFields,
    Parameters,
    System,
    SystemInputs,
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
use crate::calculations::standard::standard_calculations;
use crate::modifier::ModifierRegistry;
use crate::parameter_schema::{
    name_channel_fields,
    remove_unused_definitions,
};
use crate::scan::{
    Scan,
    ScanKind,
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
    /// Whether to skip the points that already have results in the dataset, see
    /// [`DependenceCalc`](crate::dependence::DependenceCalc).
    pub resume: bool,
}

/// The checked input of a [`Calc`]: that of the problem and that of the calculation.
#[derive(Clone)]
pub struct TypedProblemInput<B: InputData, P: InputData, I: InputData> {
    pub basis_recipe: B,
    pub parameters: P,
    pub calc_parameters: I,
    /// The problem input as JSON, without the worker.
    pub source: Value,

    /// Number of this worker, from 0. The work is divided over `workers` processes with the same
    /// input.
    pub worker: usize,
    pub workers: usize,
    /// Whether the results replace those of earlier runs, see [`ProblemInput::replace`].
    pub replace: bool,
    /// Whether to skip the points that already have results, see [`ProblemInput::resume`].
    pub resume: bool,
}

impl<B: InputData, P: InputData, I: InputData> TypedProblemInput<B, P, I> {
    /// Returns the header of the dataset with the results, for
    /// [`create_part`](cc_dataset::create_part): the problem input (`input`, JSON), the
    /// `worker` and number of `workers`, the version of this crate (`code_version`) and the `units`
    /// of all numbers outside `input`.
    pub fn header(&self) -> HashMap<String, String> {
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

/// The problems that can be selected by name, e.g. those offered by a program.
#[derive(Default)]
pub struct AvailableProblems(BTreeMap<Box<str>, Box<dyn DynProblem>>);

impl AvailableProblems {
    /// Adds `problem` under its [`name`](DynProblem::name), replacing a problem with the same name.
    pub fn insert(&mut self, problem: impl DynProblem + 'static) -> &mut Self {
        self.0.insert(problem.name().into(), Box::new(problem));

        self
    }

    /// Runs the calculation of `problem_input` on the problem that it names.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no problem with this name, or if its
    /// [`run`](DynProblem::run) fails.
    pub fn run(&self, problem_input: ProblemInput) -> Result<()> {
        self.0
            .get(&problem_input.problem_name)
            .ok_or(anyhow::anyhow!(
                "problem {} not found in {:?}",
                problem_input.problem_name,
                self.0.keys()
            ))
            .and_then(|s| s.run(problem_input))
    }

    /// Returns the names of the problems, in alphabetical order.
    pub fn problems(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(|x| x.as_ref())
    }

    /// Returns the JSON schema of the input of the problem named `problem`.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no problem with this name.
    pub fn scheme_for(&self, problem: &str) -> Result<Value> {
        self.0
            .get(problem)
            .ok_or(anyhow::anyhow!("problem {problem} not found in {:?}", self.0.keys()))
            .map(|s| s.schema().to_value())
    }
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
/// calculations it offers, scanned over the inputs that it gives modifiers of.
///
/// Usually implemented for a unit struct, which is only its name in the type system.
///
/// # Modifiers
///
/// Fields of the basis recipe and of the parameters are made scannable with the attribute
/// `#[parameter(scan)]`, which also says for which scans, see [`Scan`]. The functions below return
/// these modifiers, so a problem that only sets fields needs none of them.
///
/// A modifier that does more than set a field, e.g. scale a potential or change a part of a recipe,
/// is a [`ModifierRecipe`](crate::ModifierRecipe) written by hand. Override the function of each
/// scan that it is for:
///
/// | Function | Used by | Attributes |
/// |----------|---------|------------|
/// | [`basis_mods`](Self::basis_mods) | grids of scattering, bound states and resonances | `scan` in the basis recipe |
/// | [`params_mods`](Self::params_mods) | the same grids | `scan` in the parameters |
/// | [`bound_search_mods`](Self::bound_search_mods) | searches of bound states and resonances | `scan(bound_search)` in both |
/// | [`levels_mods`](Self::levels_mods) | grids of the energy levels | `scan(levels)` in both |
///
/// An override replaces the modifiers of the attributes, so it starts from them, with
/// [`Scan::scan_mods`] of the basis recipe or the parameters (of both, joined with `extend`, if
/// both have such fields), and adds its own.
/// A recipe for several functions is written once, in a function of its own:
///
/// ```ignore (parts of an implementation)
/// fn pec_scaling<C: 'static>() -> ModifierRecipe<MyInputs, C> {
///     pec_scaling_recipe(|i: &MyInputs| (i.params.pecs, i.params.scalings))
/// }
///
/// // in `impl Problem for MyProblem`
/// fn params_mods<C: 'static>() -> ModifierRegistry<MyInputs, C> {
///     MyParams::scan_mods(ScanKind::Grid, |i: &MyInputs| i.params)
///         .with("pec_scaling", pec_scaling())
/// }
///
/// fn bound_search_mods<C: 'static>() -> ModifierRegistry<MyInputs, C> {
///     MyParams::scan_mods(ScanKind::BoundSearch, |i: &MyInputs| i.params)
///         .with("pec_scaling", pec_scaling())
/// }
/// ```
pub trait Problem: Send + Sync + Sized + 'static {
    type BasisRecipe: InputData + Scan;
    type Params: InputData + Scan;

    const NAME: &str;
    const DESCRIPTION: &str;

    /// Checks the basis recipe and the parameters beyond their schemas.
    ///
    /// Runs on the inputs of the file, where an error stops the run before any calculation, and at
    /// every grid point of a [`DependenceCalc`](crate::DependenceCalc) on the inputs changed by
    /// the modifiers of the point, where an error is the result of this point. What
    /// [`build`](Problem::build) derives from the inputs is calculated only after the check and may
    /// rely on it.
    ///
    /// Inputs that a calculation changes itself, e.g. in a search of bound states over a parameter,
    /// are not checked. Modifiers in [`bound_search_mods`](Problem::bound_search_mods) must therefore
    /// not be able to make valid inputs invalid.
    fn validate(_basis_recipe: &Self::BasisRecipe, _params: &Self::Params) -> Result<()> {
        Ok(())
    }

    /// Builds the system on `graph`, which holds the inputs `inputs` of the basis recipe and the
    /// parameters.
    fn build(graph: GraphBuilder, inputs: ProblemInputs<Self>) -> System<ProblemInputs<Self>>;

    /// Returns the fields that name the asymptotic channels, for the schema of the input; by
    /// default `None`, for a system without named channels.
    ///
    /// A problem that gives its system [`channel_states`](cc_system::SystemBuilder::channel_states)
    /// returns the fields of their names here. If the fields depend on the basis recipe, these are
    /// all that can occur. They only describe the input: a name is looked up among the channels of
    /// the system.
    fn channel_fields() -> Option<NameFields> {
        None
    }

    /// Returns the modifiers of the basis recipe for the grids of scattering, bound-state and
    /// resonance calculations, by default those of its fields marked with `scan`.
    fn basis_mods<C: 'static>() -> ModifierRegistry<ProblemInputs<Self>, C> {
        Self::BasisRecipe::scan_mods(ScanKind::Grid, |i: &ProblemInputs<Self>| i.basis)
    }

    /// Returns the modifiers of the parameters for the same grids as
    /// [`basis_mods`](Problem::basis_mods), by default those of their fields marked with `scan`.
    fn params_mods<C: 'static>() -> ModifierRegistry<ProblemInputs<Self>, C> {
        Self::Params::scan_mods(ScanKind::Grid, |i: &ProblemInputs<Self>| i.params)
    }

    /// Returns the modifiers that bound-state searches may vary, besides the energy; by default
    /// those of the fields marked with `scan(bound_search)`.
    ///
    /// A search brackets states by their node count, so it needs parameters on which the phase
    /// integrals depend monotonically, e.g. a magnetic field or a full scaling of the potentials.
    /// The values it sets are not checked by [`validate`](Problem::validate).
    fn bound_search_mods<C: 'static>() -> ModifierRegistry<ProblemInputs<Self>, C> {
        attribute_mods::<Self, C>(ScanKind::BoundSearch)
    }

    /// Returns the modifiers that the energy levels are scanned over, by default those of the
    /// fields marked with `scan(levels)`.
    fn levels_mods<C: 'static>() -> ModifierRegistry<ProblemInputs<Self>, C> {
        attribute_mods::<Self, C>(ScanKind::Levels)
    }

    /// Returns the calculations of the problem by name, by default the [`standard_calculations`]
    /// with the modifiers above.
    ///
    /// The docs of [`SingleCalc`](crate::SingleCalc) show how to add a calculation to them or to
    /// remove one.
    fn calculations() -> Calculations<Self> {
        standard_calculations()
    }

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

/// Checks the current values of `inputs` with [`Problem::validate`].
pub(crate) fn validate_inputs<P: Problem>(inputs: &mut SystemInputs<'_, ProblemInputs<P>>) -> Result<()> {
    let Inputs { basis, params } = *inputs.handles();

    P::validate(&inputs.read(basis), &inputs.read(params))
}

/// Returns the modifiers of the fields of the basis recipe and the parameters of `P` marked for
/// `scan`.
fn attribute_mods<P: Problem, C: 'static>(scan: ScanKind) -> ModifierRegistry<ProblemInputs<P>, C> {
    P::BasisRecipe::scan_mods(scan, |i: &ProblemInputs<P>| i.basis)
        .extend(P::Params::scan_mods(scan, |i: &ProblemInputs<P>| i.params))
}

/// A calculation of the problem `P` with input `Input`, from the input of the problem to the saved
/// results.
///
/// To add a calculation, implement [`SingleCalc`](crate::SingleCalc), whose docs list the steps, and
/// wrap it in [`DependenceCalc`](crate::DependenceCalc), the implementation of this trait for
/// calculations at independent points. Implement this trait itself only for a calculation that
///
/// - uses the results of one grid point at another, e.g. to follow a state, or
/// - controls its output, e.g. writes several datasets.
///
/// Its [`run`](Self::run) then has to do what `DependenceCalc` does otherwise: go over the points,
/// take the share of this worker, or reject more than one worker, check changed inputs of the
/// problem with [`Problem::validate`], save the results, and follow or reject `replace` and
/// `resume`. The system is built by [`Problem::system`]. A dataset with the
/// [`header`](TypedProblemInput::header) of the input can be read like those of the other
/// calculations.
pub trait Calc<P: Problem>: Send + Sync {
    type Input: InputData;

    /// Returns the schema of the input, with shared definitions in `generator`.
    fn subschema(&self, generator: &mut SchemaGenerator) -> Schema {
        generator.subschema_for::<Self::Input>()
    }

    /// Returns the [`subschema`](Self::subschema) of the input with its definitions.
    fn schema(&self) -> Schema {
        let mut generator = SchemaGenerator::default();
        let mut schema = self.subschema(&mut generator);
        schema.insert("$defs".into(), generator.take_definitions(true).into());

        schema
    }

    /// Checks the input beyond its schema.
    fn validate_input(&self, _input: &Self::Input) -> Result<()> {
        Ok(())
    }

    /// Runs the calculation.
    fn run(&self, input: TypedProblemInput<P::BasisRecipe, P::Params, Self::Input>) -> Result<()>;
}

/// The object-safe form of [`Calc`], with the calculation input as JSON; implemented for every
/// `Calc`.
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
                resume: input.resume,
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
            let calcs = (P::calculations().iter())
                .map(|(name, calc)| (name.clone(), calc.subschema(generator)))
                .collect();
            name_channel_fields(P::channel_fields().as_ref(), generator);

            calcs
        })
    }

    fn run(&self, problem_input: ProblemInput) -> Result<()> {
        let calculations = P::calculations();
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
                    "properties": { "calculation": { "const": s.as_ref() } },
                    "required": ["calculation"]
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
    remove_unused_definitions(&mut schema);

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
        resume: problem_input.resume,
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

pub(crate) fn schema_validate(schema: &Value, value: &Value) -> Result<()> {
    let validator = jsonschema::validator_for(schema).context("Invalid schema")?;

    let mut errors = Vec::new();
    for err in validator.iter_errors(value) {
        push_error(&err, &mut errors);
    }
    // a value that has to match two schemas can have the same error in both
    let mut seen = HashSet::new();
    errors.retain(|x| seen.insert((x.path.clone(), x.message.clone())));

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

/// Adds the problems of the input described by `err` to `out`.
///
/// A value that matches no variant of an enum has the problems of the variant it was meant to be
/// ([`intended_variant`]), or a list of the allowed variants if that is not clear.
fn push_error(err: &jsonschema::ValidationError<'_>, out: &mut Vec<ValidationError>) {
    let message = match err.kind() {
        ValidationErrorKind::OneOfNotValid { context } | ValidationErrorKind::AnyOf { context } => {
            if let Some(errors) = intended_variant(err, context) {
                for err in errors {
                    push_error(err, out);
                }
                return;
            }

            not_allowed_message(err, &variant_names(err, context))
        }
        ValidationErrorKind::Enum { options } => not_in_enum_message(err, options),
        ValidationErrorKind::PropertyNames { error } => match error.kind() {
            ValidationErrorKind::Enum { options } => not_in_enum_message(error, options),
            _ => err.to_string(),
        },
        _ => err.to_string(),
    };

    out.push(ValidationError {
        path: path_of(err),
        message,
    });
}

/// Returns the message of the value with the error `err` that is none of `options`, an array.
fn not_in_enum_message(err: &jsonschema::ValidationError<'_>, options: &Value) -> String {
    let options = options.as_array().expect("Enum options must be a JSON array");

    not_allowed_message(err, &options.iter().collect::<Vec<_>>())
}

/// Returns the message of the value with the error `err` that is none of `allowed`.
fn not_allowed_message(err: &jsonschema::ValidationError<'_>, allowed: &[&Value]) -> String {
    if allowed.is_empty() {
        return err.to_string();
    }
    let allowed: Vec<String> = allowed.iter().map(|x| x.to_string()).collect();

    format!("{} is not one of allowed variants: {}", err.instance(), allowed.join(", "))
}

/// Returns how many levels the value with the error `inner` is below the one with the error `outer`
/// that contains it.
fn depth(inner: &jsonschema::ValidationError<'_>, outer: &jsonschema::ValidationError<'_>) -> usize {
    inner.instance_path().into_iter().count() - outer.instance_path().into_iter().count()
}

/// How well a value fits a variant of an enum that it is not valid for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VariantFit {
    /// Only the content of the variant is wrong.
    Content,
    /// The value lacks a field and has an unknown one, as if it named another variant by its key
    /// (`{"variant": ..}`).
    OtherKey,
    /// The value has another type or tag (`{"type": "variant", ..}`).
    OtherVariant,
}

impl VariantFit {
    /// Returns the fit of the value with the error `err` to the variant with the errors `variant`.
    fn new(err: &jsonschema::ValidationError<'_>, variant: &[jsonschema::ValidationError<'_>]) -> Self {
        let has = |max_depth, is_kind: fn(&ValidationErrorKind) -> bool| {
            variant.iter().any(|x| depth(x, err) <= max_depth && is_kind(x.kind()))
        };

        if has(0, |x| {
            matches!(x, ValidationErrorKind::Type { .. } | ValidationErrorKind::Enum { .. })
        }) || has(1, |x| matches!(x, ValidationErrorKind::Constant { .. }))
        {
            Self::OtherVariant
        } else if has(0, |x| matches!(x, ValidationErrorKind::Required { .. }))
            && has(0, |x| matches!(x, ValidationErrorKind::AdditionalProperties { .. }))
        {
            Self::OtherKey
        } else {
            Self::Content
        }
    }
}

/// Returns the errors of the variant that the value with the error `err` was meant to be, from the
/// errors of each of the `variants`, or `None` if it is not clear.
fn intended_variant<'a, 'b>(
    err: &jsonschema::ValidationError<'_>,
    variants: &'a [Vec<jsonschema::ValidationError<'b>>],
) -> Option<&'a Vec<jsonschema::ValidationError<'b>>> {
    let with_fit = |fit| variants.iter().filter(move |x| VariantFit::new(err, x) == fit);

    // a missing tag is an error of the content of every variant, so the one with the fewest others
    // is taken
    if let Some(variant) = with_fit(VariantFit::Content).min_by_key(|x| x.len()) {
        return Some(variant);
    }
    let mut candidates = with_fit(VariantFit::OtherKey);

    candidates.next().filter(|_| candidates.next().is_none())
}

/// Returns the names of the `variants`, given by their errors, that the value with the error `err`
/// does not have.
fn variant_names<'a>(
    err: &jsonschema::ValidationError<'_>,
    variants: &'a [Vec<jsonschema::ValidationError<'_>>],
) -> Vec<&'a Value> {
    let mut names = Vec::new();
    for variant in variants {
        let is_key = VariantFit::new(err, variant) == VariantFit::OtherKey;
        for x in variant {
            match (x.kind(), depth(x, err)) {
                (ValidationErrorKind::Constant { expected_value }, 0 | 1) => names.push(&**expected_value),
                (ValidationErrorKind::Enum { options }, 0) => names.extend(options.as_array().into_iter().flatten()),
                (ValidationErrorKind::Required { property }, 0) if is_key => names.push(property),
                _ => {}
            }
        }
    }

    names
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

#[cfg(test)]
mod tests {
    use atomic_systems::interactions::Interactions;
    use serde_json::json;

    use super::*;
    use crate::calculations::scattering::LinearRefStep;
    use crate::grid::GridParams;

    /// The names do not depend on the order in which the problems are added.
    #[test]
    fn test_available_problems_sorted() {
        struct Named(&'static str);

        impl DynProblem for Named {
            fn name(&self) -> &str {
                self.0
            }

            fn schema(&self) -> Schema {
                Schema::default()
            }

            fn run(&self, _problem_input: ProblemInput) -> Result<()> {
                Ok(())
            }
        }

        let mut available = AvailableProblems::default();
        for name in ["d", "b", "e", "a", "c"] {
            available.insert(Named(name));
        }

        assert!(available.problems().eq(["a", "b", "c", "d", "e"]));
    }

    /// Returns the paths and messages of the problems of `value` as a `T`.
    fn problems<T: JsonSchema>(value: Value) -> Vec<(String, String)> {
        match schema_validate(schemars::schema_for!(T).as_value(), &value) {
            Ok(()) => vec![],
            Err(error) => (error.downcast::<ValidationErrors>().unwrap().0.into_iter())
                .map(|x| (x.path, x.message))
                .collect(),
        }
    }

    /// Checks that `value` as a `T` has a single problem, at `path` and with `message` in its
    /// message.
    #[track_caller]
    fn assert_problem<T: JsonSchema>(value: Value, path: &str, message: &str) {
        let problems = problems::<T>(value);
        assert!(
            matches!(&problems[..], [(p, m)] if p == path && m.contains(message)),
            "{problems:?}"
        );
    }

    /// Regression: problems inside enums and `Option`s were dropped, so unknown fields there were
    /// ignored without a message.
    #[test]
    fn test_unknown_field_in_enum() {
        let step = json!({ "type": "error_estimated", "dr_min": [1.0, "bohr"], "dr_max": [2.0, "bohr"] });
        assert_eq!(problems::<Option<LinearRefStep>>(step.clone()), []);

        let mut unknown = step.clone();
        unknown["tolerence"] = json!(1e-3);
        assert_problem::<LinearRefStep>(unknown.clone(), "(root)", "'tolerence' was unexpected");
        assert_problem::<Option<LinearRefStep>>(unknown.clone(), "(root)", "'tolerence' was unexpected");

        let nested = json!({ "type": "transitioned", "transition_point": [1.0, "bohr"], "before": step, "after": unknown });
        assert_problem::<LinearRefStep>(nested, "after", "'tolerence' was unexpected");

        let power = json!({ "n": 6, "d": [-1.0, "Hartree"], "r_e": [1.0, "bohr"], "dd": 3 });
        let pec = json!({ "analytic": { "power_law": [power] } });
        assert_problem::<Interactions>(pec, "analytic.power_law.0", "'dd' was unexpected");
    }

    #[test]
    fn test_wrong_enum_content() {
        // an unknown field instead of a required one: both are reported for the tagged variant
        let step = json!({ "type": "fixed", "drr": [1.0, "bohr"] });
        let messages: Vec<String> = problems::<LinearRefStep>(step).into_iter().map(|x| x.1).collect();
        assert_eq!(messages.len(), 2, "{messages:?}");
        assert!(messages.iter().any(|x| x.contains("'drr' was unexpected")), "{messages:?}");
        assert!(
            messages.iter().any(|x| x.contains("\"dr\" is a required property")),
            "{messages:?}"
        );

        assert_problem::<LinearRefStep>(json!({ "dr": [1.0, "bohr"] }), "(root)", "\"type\" is a required property");

        let grid = json!({ "type": "cartesian", "components": [{ "type": "points", "name": "x", "values": 1 }] });
        assert_problem::<GridParams>(grid, "components.0.values", "is not of type \"array\"");
    }

    #[test]
    fn test_unknown_variant() {
        // the unit is wrong as well, but its variants are not those of the step
        let step = json!({ "type": "fixd", "dr": [1.0, "bhor"] });
        let variants = "allowed variants: \"fixed\", \"error_estimated\", \"transitioned\"";
        assert_problem::<LinearRefStep>(step, "(root)", variants);

        for value in [json!({ "analitic": {} }), json!("analitic")] {
            let problems = problems::<Interactions>(value);
            assert_eq!(problems.len(), 1, "{problems:?}");
            assert!(problems[0].1.contains("allowed variants"), "{problems:?}");
        }
        assert_problem::<Interactions>(json!({ "analitic": {} }), "(root)", "\"analytic\"");
    }
}
