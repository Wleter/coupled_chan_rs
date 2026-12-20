use std::collections::BTreeMap;

use anyhow::{
    Context,
    Result,
};
use cc_system::graph::{
    GraphBuilder,
    GraphParameters,
    System,
};
use schemars::{
    Schema,
    SchemaGenerator,
};
use serde_json::Value;

use crate::InputData;
use crate::problems::{
    DynProblem,
    ProblemInput,
    TypedProblemInput,
    parse_input,
    problem_schema,
    unknown_calculation,
    validate_calc_parameters,
};

/// The input handles of a problem system: those of the basis recipe and those of the parameters.
#[derive(Clone, Copy, Debug)]
pub struct Inputs<B, P> {
    pub basis: B,
    pub params: P,
}

/// The input handles of the system of the problem `P`.
pub type ProblemInputs<P> =
    Inputs<<<P as Problem>::BasisRecipe as GraphParameters>::Inputs, <<P as Problem>::Params as GraphParameters>::Inputs>;

/// The calculations of the problem `P` by name.
pub type Calculations<P> = BTreeMap<Box<str>, Box<dyn DynCalc<P>>>;

/// A physical problem: a system built on a graph from a basis recipe and parameters, and the
/// calculations it offers.
pub trait Problem: Send + Sync + Sized + 'static {
    type BasisRecipe: InputData + GraphParameters;
    type Params: InputData + GraphParameters;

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
                worker: input.worker,
                workers: input.workers,
            },
        )
    }
}

/// Wraps a [`Problem`] as a [`DynProblem`], next to the problems of the previous API.
pub struct GraphProblem<P>(pub P);

impl<P: Problem> DynProblem for GraphProblem<P> {
    fn name(&self) -> &str {
        P::NAME
    }

    fn schema(&self) -> Schema {
        problem_schema::<P::BasisRecipe, P::Params>(P::NAME, P::DESCRIPTION, |generator| {
            (self.0.calculations().iter())
                .map(|(name, calc)| (name.clone(), calc.subschema(generator)))
                .collect()
        })
    }

    fn run(&self, problem_input: ProblemInput) -> Result<()> {
        let calculations = self.0.calculations();
        let (calculation, input) = parse_input::<P::BasisRecipe, P::Params>(problem_input)?;
        P::validate(&input.basis_recipe, &input.parameters).context("invalid problem input")?;

        let calculation = calculations
            .get(&calculation)
            .ok_or_else(|| unknown_calculation(&calculation, calculations.keys()))?;
        validate_calc_parameters(&calculation.schema(), &input.calc_parameters)?;

        calculation.run(input)
    }
}
