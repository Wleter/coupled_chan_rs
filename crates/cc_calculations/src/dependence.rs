use std::fs::remove_file;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{
    AtomicUsize,
    Ordering,
};
use std::sync::{
    Arc,
    Mutex,
};

use anyhow::{
    Context,
    Error,
    Result,
    bail,
    ensure,
};
use cc_dataset::arrow_array::{
    ArrayRef,
    RecordBatch,
};
use cc_dataset::arrow_schema::{
    Field,
    Schema as ArrowSchema,
};
use cc_dataset::{
    PartWriter,
    create_part,
    list_parts,
};
use cc_system::{
    System,
    SystemInputs,
};
use indicatif::{
    ProgressBar,
    ProgressStyle,
};
use rayon::prelude::*;
use schemars::{
    JsonSchema,
    Schema,
    SchemaGenerator,
};
use serde::Deserialize;
use serde_json::Value;

use crate::InputData;
use crate::grid::{
    GridParams,
    GridPoint,
    ParameterName,
};
use crate::modifier::{
    ModifierRegistry,
    Modify,
};
use crate::parameter_schema::name_grid_parameters;
use crate::problem::{
    Calc,
    Problem,
    ProblemInputs,
    TypedProblemInput,
    validate_inputs,
};
use crate::record::{
    ColumnValue,
    Record,
    with_quantity_name,
};
use crate::resume::CalculatedPoints;

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields, rename = "DependenceCalcInput<{C}>")]
pub struct DependenceCalcInput<C> {
    /// Directory of the dataset, created if it does not exist. Every run adds its own file to it.
    pub save_filepath: PathBuf,

    #[serde(flatten)]
    pub calc: C,
    /// The points at which the calculation is repeated; without a grid it runs once.
    #[serde(default)]
    pub grid: Option<GridParams>,

    /// How the points of the grid are divided over threads, by default over all of the processor.
    #[serde(default)]
    pub parallelism: Parallelism,
}

#[derive(Clone, Copy, Debug, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum Parallelism {
    /// The given number of threads.
    Rayon(usize),
    /// One point after another.
    Seq,
}

impl Default for Parallelism {
    fn default() -> Self {
        Parallelism::Rayon(rayon::current_num_threads())
    }
}

/// A calculation at one point: one evaluation on a system with inputs `I`.
///
/// This is the trait to implement for a new calculation. [`DependenceCalc`] runs it once or over a
/// grid and saves the results. A calculation that needs the results of several grid points at once,
/// or its own output, implements [`Calc`] instead.
///
/// # Adding a calculation
///
/// 1. Define the input, a type that derives `Clone`, `Deserialize` and `JsonSchema`. Its fields are
///    given in `calculation_parameters` of an input file. A calculation without an input has `()`.
/// 2. Define the result, a type that derives [`Record`]. Its fields are the columns of the dataset.
/// 3. Implement `SingleCalc`: [`calculate`](Self::calculate) returns the results on a system, each
///    of them a row of the dataset. An error is saved in a row of its own and does not stop the
///    other points of a grid.
/// 4. List the inputs of the calculation that a grid can change, as a [`ModifierRegistry`].
/// 5. Create a [`DependenceCalc`] from the calculation and its modifiers, extended by those of the
///    problem that make sense for it, e.g. [`Problem::levels_mods`].
/// 6. Implement [`Problem::calculations`]: `insert` the calculation into the map of
///    [`standard_calculations`](crate::standard_calculations), under the name that selects it in an
///    input file. `remove` drops a calculation that the problem should not offer.
///
/// # Examples
///
/// The number of channels that are open at a given energy:
///
/// ```
/// use anyhow::Result;
/// use cc_calculations::{
///     Calculations,
///     DependenceCalc,
///     ModifierRecipe,
///     ModifierRegistry,
///     Problem,
///     Record,
///     SingleCalc,
///     standard_calculations,
/// };
/// use cc_system::{
///     System,
///     au,
/// };
/// use schemars::JsonSchema;
/// use serde::Deserialize;
/// use unit_systems::quantities::Scalar;
/// use unit_systems::quantities::phys_quantities::Energy;
///
/// #[derive(Clone, Deserialize, JsonSchema)]
/// #[schemars(deny_unknown_fields)]
/// struct OpenChannelsInput {
///     energy: Scalar<Energy>,
/// }
///
/// #[derive(Record)]
/// struct OpenChannels {
///     open_channels: u64,
/// }
///
/// struct OpenChannelsCalc;
///
/// impl<I> SingleCalc<I> for OpenChannelsCalc {
///     type Input = OpenChannelsInput;
///     type Data = OpenChannels;
///
///     fn calculate(
///         &self,
///         system: &mut System<I>,
///         input: &mut OpenChannelsInput,
///     ) -> impl IntoIterator<Item = Result<OpenChannels>> {
///         let energy = au(&input.energy);
///         let states = system.asymptotic_states();
///         let thresholds = &states.eigenstates.levels.asymptote;
///         let open_channels = thresholds.iter().filter(|&&x| x < energy).count() as u64;
///
///         [Ok(OpenChannels { open_channels })]
///     }
/// }
///
/// fn open_channels_mods<I: 'static>() -> ModifierRegistry<I, OpenChannelsInput> {
///     ModifierRegistry::new().with(
///         "energy",
///         ModifierRecipe::set_calc(|c: &mut OpenChannelsInput, e: &Scalar<Energy>| {
///             c.energy = e.clone()
///         }),
///     )
/// }
///
/// /// The content of `Problem::calculations` of the problem `P`.
/// fn calculations<P: Problem>() -> Calculations<P> {
///     let modifiers = P::levels_mods().extend(open_channels_mods());
///     let open_channels = DependenceCalc::new(OpenChannelsCalc, modifiers);
///
///     let mut calculations = standard_calculations();
///     calculations.insert("open channels scan".into(), Box::new(open_channels));
///     calculations.remove("reactive scattering scan");
///
///     calculations
/// }
/// ```
pub trait SingleCalc<I>: Send + Sync {
    type Input: InputData;
    type Data: Record + Send + Sync + 'static;

    /// Returns the schema of the input, with shared definitions in `generator`; by default that of
    /// the type.
    ///
    /// The fields of the input have to be `properties` of the schema itself, not of a definition
    /// that it refers to.
    fn input_schema(&self, generator: &mut SchemaGenerator) -> Schema {
        Self::Input::json_schema(generator)
    }

    /// Checks the input beyond its schema.
    fn validate_input(&self, _input: &Self::Input) -> Result<()> {
        Ok(())
    }

    /// Returns the results of the calculation on `system` with `input`; both may be changed (for
    /// example by a search over a parameter).
    fn calculate(&self, system: &mut System<I>, input: &mut Self::Input) -> impl IntoIterator<Item = Result<Self::Data>>;
}

/// Runs a [`SingleCalc`] once, or at every point of a grid of values set by the named modifiers
/// of `registry`.
///
/// Every point starts from the system built from the problem input, with its outputs computed
/// once before the grid, and from the calculation input of the problem input; the point's
/// modifiers are then applied to copies of both. Points are therefore independent of each other
/// and of their order, and a copy shares every value its modifiers do not affect.
///
/// The changed inputs of the problem are checked by [`Problem::validate`] before the calculation of
/// the point. If they are invalid, the error is the only result of the point, and the other points
/// are calculated. Changes of the inputs by the calculation itself, e.g. by a search over a
/// parameter, are not checked.
///
/// The results are written to a dataset, to which any number of runs can add at the same time.
/// Every run writes one part with a row per result, as soon as it is calculated, and one row for a
/// point without results. The columns are:
///
/// - the parameters of the grid by [name](ParameterName), in atomic units, marked with their
///   quantity (null at points that do not set the parameter, e.g. of another component of a
///   [`GridParams::Sum`]);
/// - the columns of the [`Record`], null if the calculation failed or found nothing;
/// - `error`, the message of a failed calculation or of the check of the inputs.
///
/// The header has the problem input (`input`, JSON), the `worker` and number of `workers`, the
/// version of this crate (`code_version`) and the `units` of all numbers outside `input`.
///
/// With [`replace`](crate::problem::ProblemInput::replace), the parts that were in the dataset at the
/// start of the run are removed at its end. They are kept if the run is interrupted or any
/// calculation failed. Only a single worker can replace, because workers would remove the parts of
/// each other.
///
/// With [`resume`](crate::problem::ProblemInput::resume), the points that already have a result in the
/// dataset, or for which nothing was found, are skipped, and the others are written to a new part.
/// Points with only errors are calculated again. A point with several results is skipped also if
/// its calculation failed or was interrupted after some of them. Only results of the same problem
/// input count, except for the grid, `parallelism` and `save_filepath`.
pub struct DependenceCalc<I, S: SingleCalc<I>> {
    single_calc: S,
    registry: ModifierRegistry<I, S::Input>,
}

impl<I, S: SingleCalc<I>> DependenceCalc<I, S> {
    /// Creates the calculation of `single_calc` with grid values from the modifiers of
    /// `registry`.
    ///
    /// # Panics
    ///
    /// Panics if a modifier has the name of a column of the results.
    pub fn new(single_calc: S, registry: ModifierRegistry<I, S::Input>) -> Self {
        for column in result_columns::<S::Data>() {
            let name = column.name();
            assert!(!registry.contains(name), "modifier {name} has the name of a result column");
        }

        Self { single_calc, registry }
    }

    /// Returns the schema of the input, in which the grid has the parameters of the modifiers.
    pub(crate) fn input_schema_with_grid(&self, generator: &mut SchemaGenerator) -> Schema {
        let mut schema = DependenceCalcInput::<S::Input>::json_schema(generator);
        let input = self.single_calc.input_schema(generator);
        let fields = input.get("properties").and_then(Value::as_object);
        let properties = schema.get_mut("properties").and_then(Value::as_object_mut);
        properties
            .expect("the input is a struct")
            .extend(fields.into_iter().flatten().map(|(key, x)| (key.clone(), x.clone())));
        name_grid_parameters(&mut schema, &self.registry, generator);

        schema
    }
}

impl<I: Clone, S: SingleCalc<I>> DependenceCalc<I, S> {
    /// Evaluates the single calculation on copies of `system` and `input` with `modifiers`
    /// applied, passing each result to `save`, or `None` once if there are none.
    ///
    /// Inputs changed by modifiers are first checked by `validate`, whose error is passed to `save`
    /// as the only result. Without modifiers they are those of `system`, which have to be valid.
    ///
    /// # Errors
    ///
    /// Returns the first error of `save`, after which no further result is calculated.
    fn evaluate(
        &self,
        system: &System<I>,
        input: &S::Input,
        modifiers: &[Box<dyn Modify<I, S::Input>>],
        validate: impl Fn(&mut SystemInputs<I>) -> Result<()>,
        mut save: impl FnMut(Result<Option<S::Data>>) -> Result<()>,
    ) -> Result<()> {
        let mut system = system.clone();
        let mut input = input.clone();

        let mut inputs = system.inputs_mut();
        for modifier in modifiers {
            modifier.apply(&mut inputs, &mut input);
        }
        if !modifiers.is_empty()
            && let Err(error) = validate(&mut inputs)
        {
            return save(Err(error));
        }

        let mut is_empty = true;
        for result in self.single_calc.calculate(&mut system, &mut input) {
            is_empty = false;
            save(result.map(Some))?;
        }
        if is_empty {
            save(Ok(None))?;
        }

        Ok(())
    }

    /// Returns the grid parameters and all columns of a part, which start with those of the
    /// parameters.
    fn columns(&self, grid: Option<&GridParams>) -> Result<(Vec<ParameterName>, Vec<Field>)> {
        let parameters = grid.map_or(Ok(vec![]), |grid| grid.names(&self.registry))?;
        let mut columns: Vec<Field> = (parameters.iter())
            .map(|name| {
                let field = Option::<f64>::field(&name.to_string());

                match self.registry.quantity(&name.modifier) {
                    Some(quantity) => with_quantity_name(field, quantity.into()),
                    None => field,
                }
            })
            .collect();
        columns.extend(result_columns::<S::Data>());

        Ok((parameters, columns))
    }

    /// Returns the indices of the points of `grid` for the worker `worker` of `workers`: every
    /// `workers`-th one from `worker` on, without those in `calculated`. Without a grid the only
    /// point is 0, for every worker.
    ///
    /// The calculated points are left out last, so that the points of a worker do not depend on
    /// what the others have calculated when it starts.
    fn points(
        &self,
        grid: Option<&GridParams>,
        worker: usize,
        workers: usize,
        calculated: &CalculatedPoints,
    ) -> Result<Vec<usize>> {
        let Some(grid) = grid else {
            return Ok(if calculated.contains(&[]) { vec![] } else { vec![0] });
        };
        let parameters = grid.names(&self.registry)?;

        let mut points = vec![];
        for index in (0..grid.size()).skip(worker).step_by(workers) {
            let point = grid
                .get(index, &self.registry)
                .with_context(|| format!("grid point {index}"))?;
            if !calculated.contains(&parameter_values(&parameters, &point)) {
                points.push(index);
            }
        }

        Ok(points)
    }

    /// Runs the calculation at the points of `grid` given by `execution`, or once without a
    /// grid, and passes the point and each of its results to `save`, in arbitrary order. A point
    /// without results is passed once, with `None`, and one with inputs rejected by `validate`
    /// once, with the error.
    ///
    /// These errors and those of single results are also printed, and do not stop the others.
    /// Returns their number.
    ///
    /// # Errors
    ///
    /// Returns an error if a value of the grid is invalid or `save` fails, without calculating the
    /// remaining points.
    fn scan(
        &self,
        mut system: System<I>,
        calc: &S::Input,
        grid: Option<&GridParams>,
        execution: Execution,
        validate: impl Fn(&mut SystemInputs<I>) -> Result<()> + Sync,
        save: impl Fn(&GridPoint<dyn Modify<I, S::Input>>, Result<Option<S::Data>, &Error>) -> Result<()> + Sync,
    ) -> Result<usize>
    where
        System<I>: Send,
    {
        system.compute_outputs();

        let failed = AtomicUsize::new(0);
        let evaluate = |system: &System<I>, index, point: &GridPoint<_>| {
            self.evaluate(system, calc, &point.modifiers, &validate, |result| match result {
                Ok(data) => save(point, Ok(data)),
                Err(error) => {
                    eprintln!("error at point {index} {:?}: {error:#}", point.numbers);
                    failed.fetch_add(1, Ordering::Relaxed);

                    save(point, Err(&error))
                }
            })
        };

        if let Some(grid) = grid {
            // each split of the points gets a copy of `system`, which `evaluate` copies again per
            // point, so that the split's copy stays at the built state
            ParallelExecutor::new(system)
                .with_parallelism(execution.parallelism)
                .par_execute(execution.points, |system, index| {
                    let point = grid
                        .get(index, &self.registry)
                        .with_context(|| format!("grid point {index}"))?;

                    evaluate(system, index, &point)
                })?;
        } else {
            evaluate(&system, 0, &GridPoint::empty())?;
        }

        Ok(failed.into_inner())
    }

    /// Checks the directory of the results, the names and values of the grid and the input of the
    /// single calculation.
    fn validate(&self, input: &DependenceCalcInput<S::Input>) -> Result<()> {
        let path = &input.save_filepath;
        if path.extension().is_some_and(|x| x == "jsonl") {
            bail!(
                "save_filepath {} names a file, but the calculation writes to a directory",
                path.display()
            );
        }
        if let Some(grid) = &input.grid {
            grid.names(&self.registry)?;
            grid.validate_grid(&self.registry)?;
        }

        self.single_calc.validate_input(&input.calc)
    }

    /// Runs the calculation, with the inputs of the grid points checked by `validate`, writing the
    /// results to the part created by `create` from the columns, and returns the output of the
    /// finished part and the number of failed calculations.
    fn write_part<W: Write + Send>(
        &self,
        system: System<I>,
        calc: &S::Input,
        grid: Option<&GridParams>,
        execution: Execution,
        validate: impl Fn(&mut SystemInputs<I>) -> Result<()> + Sync,
        create: impl FnOnce(Vec<Field>) -> Result<PartWriter<W>>,
    ) -> Result<(W, usize)>
    where
        System<I>: Send,
    {
        let (parameters, columns) = self.columns(grid)?;
        let part = Mutex::new(create(columns.clone())?);
        let schema = Arc::new(ArrowSchema::new(columns));

        let failed = self.scan(system, calc, grid, execution, validate, |point, result| {
            let mut row: Vec<ArrayRef> = (parameter_values(&parameters, point).iter())
                .map(ColumnValue::to_row)
                .collect();
            match &result {
                Ok(data) => row.extend(data.row()),
                Err(_) => row.extend(None::<S::Data>.row()),
            }
            let error = result.err().map(|error| format!("{error:#}"));
            row.push(error.to_row());

            let row = RecordBatch::try_new(Arc::clone(&schema), row)?;
            part.lock().expect("a thread panicked while writing").write(&row)?;

            Ok(())
        })?;

        let output = part.into_inner().expect("a thread panicked while writing").finish()?;

        Ok((output, failed))
    }
}

/// The column with the error of a failed calculation, null for a successful one.
pub(crate) const ERROR_COLUMN: &str = "error";

/// Returns the columns after those of the grid parameters.
fn result_columns<D: Record>() -> impl Iterator<Item = Field> {
    D::columns().into_iter().chain([Option::<String>::field(ERROR_COLUMN)])
}

/// Returns the numbers of `parameters` at `point`, `None` for those that it does not set.
fn parameter_values<M: ?Sized>(parameters: &[ParameterName], point: &GridPoint<M>) -> Vec<Option<f64>> {
    (parameters.iter())
        .map(|name| {
            let i = point.names.iter().position(|x| x == name)?;
            point.numbers[i].as_f64()
        })
        .collect()
}

impl<P, S> Calc<P> for DependenceCalc<ProblemInputs<P>, S>
where
    P: Problem,
    S: SingleCalc<ProblemInputs<P>>,
{
    type Input = DependenceCalcInput<S::Input>;

    fn subschema(&self, generator: &mut SchemaGenerator) -> Schema {
        self.input_schema_with_grid(generator)
    }

    fn validate_input(&self, input: &Self::Input) -> Result<()> {
        self.validate(input)
    }

    fn run(&self, input: TypedProblemInput<P::BasisRecipe, P::Params, Self::Input>) -> Result<()> {
        let header = input.header();
        ensure!(
            !input.replace || input.workers == 1,
            "results cannot be replaced by a run divided over workers"
        );
        ensure!(
            !(input.replace && input.resume),
            "a run cannot both resume and replace earlier ones"
        );
        let replace = input.replace;
        let DependenceCalcInput {
            save_filepath,
            calc,
            grid,
            parallelism,
        } = input.calc_parameters;

        let calculated = if input.resume {
            let (parameters, columns) = self.columns(grid.as_ref())?;
            CalculatedPoints::read(&save_filepath, &header, &columns, parameters.len())?
        } else {
            CalculatedPoints::default()
        };
        let points = self.points(grid.as_ref(), input.worker, input.workers, &calculated)?;
        if input.resume {
            println!("{} points left to calculate", points.len());
            if points.is_empty() {
                return Ok(());
            }
        }

        let replaced = if replace {
            list_parts(&save_filepath).with_context(|| format!("could not read {}", save_filepath.display()))?
        } else {
            Vec::new()
        };

        let system = P::system(input.basis_recipe, input.parameters);
        let execution = Execution { points, parallelism };
        let (mut file, failed) =
            self.write_part(system, &calc, grid.as_ref(), execution, validate_inputs::<P>, |columns| {
                Ok(create_part(&save_filepath, columns, header)?)
            })?;
        file.sync()
            .with_context(|| format!("could not write to {}", save_filepath.display()))?;
        println!("Successfully saved to {}", save_filepath.display());

        if replaced.is_empty() {
            return check_failed(failed);
        }
        check_failed(failed).context("results of earlier runs were not removed")?;
        for part in &replaced {
            remove_file(part).with_context(|| format!("could not remove {}", part.display()))?;
        }
        println!("Removed {} files of earlier runs", replaced.len());

        Ok(())
    }
}

/// The indices of the points of a grid to calculate and the threads for them.
struct Execution {
    points: Vec<usize>,
    parallelism: Parallelism,
}

/// Returns an error if any calculation of a scan failed.
fn check_failed(failed: usize) -> Result<()> {
    if failed > 0 {
        bail!("{failed} calculations failed, all others were saved");
    }

    Ok(())
}

pub struct ParallelExecutor<T> {
    indicator: Indicator,
    parallelism: Parallelism,
    execute: T,
}

impl<T: Send + Clone> ParallelExecutor<T> {
    pub fn new(execute: T) -> Self {
        Self {
            indicator: Default::default(),
            parallelism: Default::default(),
            execute,
        }
    }

    pub fn with_indicator(mut self, indicator: Indicator) -> Self {
        self.indicator = indicator;

        self
    }

    pub fn with_parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;

        self
    }

    /// Calls `op` with a copy of the executed value for every element of `data`.
    ///
    /// # Errors
    ///
    /// Returns an error of `op`. Elements that were not started before it are skipped.
    pub fn par_execute<D, F>(mut self, data: Vec<D>, op: F) -> Result<()>
    where
        D: Send,
        F: Fn(&mut T, D) -> Result<()> + Sync + Send,
    {
        let bar = match self.indicator {
            Indicator::Progress(style) => Some(ProgressBar::new(data.len() as u64).with_style(style)),
            Indicator::None => None,
        };

        let op = |execute: &mut T, d| {
            if let Some(b) = &bar {
                b.inc(1);
            }

            op(execute, d)
        };

        let result = match self.parallelism {
            Parallelism::Rayon(n) => {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build()?;
                pool.install(|| data.into_par_iter().try_for_each_with(self.execute, op))
            }
            Parallelism::Seq => data.into_iter().try_for_each(|d| op(&mut self.execute, d)),
        };

        if let Some(b) = &bar {
            b.finish();
        }

        result
    }
}

#[derive(Clone)]
pub enum Indicator {
    Progress(ProgressStyle),
    None,
}

impl Default for Indicator {
    fn default() -> Self {
        Self::Progress(default_progress_style())
    }
}

pub fn default_progress_style() -> ProgressStyle {
    ProgressStyle::with_template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos:>7}/{len:7} ({eta})")
        .unwrap()
        .progress_chars("#>-")
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_ipc::reader::StreamReader;
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::types::Float64Type;
    use serde_json::json;
    use unit_systems::quantities::Scalar;
    use unit_systems::quantities::phys_quantities::Length;

    use super::*;
    use crate::grid::NamedValue;
    use crate::modifier::{
        ModifierLookup,
        ModifierRecipe,
    };
    use crate::record::QUANTITY_KEY;
    use crate::toy::{
        Params,
        ParamsInputs,
        default_toy,
    };

    /// The toy system ([`crate::toy`]), whose asymptotic trace is `B Σ (l + 1)`.
    fn toy(builds: Arc<AtomicUsize>) -> System<ParamsInputs> {
        crate::toy::toy(Params::default(), builds).system
    }

    #[derive(Clone, Default, Deserialize, schemars::JsonSchema)]
    struct TraceInput {
        shift: f64,
    }

    impl Record for (usize, f64) {
        fn columns() -> Vec<Field> {
            vec![u64::field("size"), f64::field("trace")]
        }

        fn row(&self) -> Vec<ArrayRef> {
            vec![(self.0 as u64).to_row(), self.1.to_row()]
        }
    }

    /// Returns the number of channels and the trace of the asymptotic Hamiltonian plus `shift`.
    struct TraceCalc;

    impl<I> SingleCalc<I> for TraceCalc {
        type Input = TraceInput;
        type Data = (usize, f64);

        fn calculate(
            &self,
            system: &mut System<I>,
            input: &mut TraceInput,
        ) -> impl IntoIterator<Item = Result<(usize, f64)>> {
            let asymptotic = system.asymptotic();
            let trace: f64 = (asymptotic.blocks.iter())
                .map(|block| (0..block.nrows()).map(|i| block[(i, i)]).sum::<f64>())
                .sum();

            [Ok((system.channels().size(), trace + input.shift))]
        }
    }

    fn trace_dependence() -> DependenceCalc<ParamsInputs, TraceCalc> {
        let registry = ModifierRegistry::new()
            .with("l_max", ModifierRecipe::set_input(|i: &ParamsInputs| i.l_max))
            .with("m_max", ModifierRecipe::set_input(|i: &ParamsInputs| i.m_max))
            .with("magnetic_field", ModifierRecipe::set_input(|i: &ParamsInputs| i.b_field))
            .with("shift", ModifierRecipe::set_calc(|c: &mut TraceInput, s: &f64| c.shift = *s));

        DependenceCalc::new(TraceCalc, registry)
    }

    /// Returns the results of `calc` on `system` at the point given by named values.
    fn evaluate(
        calc: &DependenceCalc<ParamsInputs, TraceCalc>,
        system: &System<ParamsInputs>,
        values: &[(&str, serde_json::Value)],
    ) -> Vec<(usize, f64)> {
        let modifiers: Vec<_> = (values.iter())
            .map(|(name, value)| calc.registry.create(name, value.clone()).unwrap())
            .collect();

        let mut results = Vec::new();
        calc.evaluate(
            system,
            &TraceInput::default(),
            &modifiers,
            |_| Ok(()),
            |data| {
                results.extend(data?);
                Ok(())
            },
        )
        .unwrap();

        results
    }

    #[test]
    fn test_point_modifiers() {
        let builds = Arc::new(AtomicUsize::new(0));
        let mut system = toy(Arc::clone(&builds));
        system.compute_outputs();
        let calc = trace_dependence();

        // l ≤ 1, |m| ≤ 1: B Σ (l + 1) = 2 · (3 · 1 + 3 · 2)
        assert_eq!(evaluate(&calc, &system, &[]), [(6, 18.0)]);
        assert_eq!(builds.load(Ordering::Relaxed), 1);

        // l ≤ 2, m = 0: 3 · (1 + 2 + 3) + 0.5, with one construction of the basis for both changes
        let values = [
            ("l_max", json!(2)),
            ("m_max", json!(0)),
            ("magnetic_field", json!(3.0)),
            ("shift", json!(0.5)),
        ];
        assert_eq!(evaluate(&calc, &system, &values), [(3, 18.5)]);
        assert_eq!(builds.load(Ordering::Relaxed), 2);

        let reversed: Vec<_> = values.iter().rev().cloned().collect();
        assert_eq!(evaluate(&calc, &system, &reversed), [(3, 18.5)]);
    }

    #[test]
    fn test_points_independent() {
        let builds = Arc::new(AtomicUsize::new(0));
        let mut system = toy(Arc::clone(&builds));
        system.compute_outputs();
        let calc = trace_dependence();

        assert_eq!(evaluate(&calc, &system, &[("magnetic_field", json!(3.0))]), [(6, 27.0)]);
        assert_eq!(evaluate(&calc, &system, &[("l_max", json!(0))]), [(3, 6.0)]);
        assert_eq!(evaluate(&calc, &system, &[]), [(6, 18.0)]);
        // a magnetic field point reuses the basis of the built system
        assert_eq!(builds.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn test_first_error_stops() {
        for parallelism in [Parallelism::Seq, Parallelism::Rayon(1)] {
            let calls = AtomicUsize::new(0);
            let result = ParallelExecutor::new(())
                .with_indicator(Indicator::None)
                .with_parallelism(parallelism)
                .par_execute((0..100).collect(), |_, i| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    anyhow::ensure!(i < 3, "failed at {i}");
                    Ok(())
                });

            assert!(result.unwrap_err().to_string().starts_with("failed at"));
            assert!(calls.into_inner() < 100);
        }
    }

    #[test]
    fn test_validate_grid() {
        let registry = trace_dependence().registry;
        let points = |name: &str, values: Vec<serde_json::Value>| GridParams::Points {
            name: name.into(),
            values,
        };

        let grid = GridParams::Sum {
            components: vec![
                points("l_max", vec![json!(1), json!(2)]),
                GridParams::Linear {
                    start: NamedValue::new("magnetic_field", json!(0.0)),
                    end: NamedValue::new("magnetic_field", json!(1.0)),
                    n: 3,
                },
            ],
        };
        grid.validate_grid(&registry).unwrap();

        let unknown = points("mass", vec![json!(1.0)]).validate_grid(&registry).unwrap_err();
        assert!(unknown.to_string().starts_with("unknown dependence type mass"));

        // the invalid value is not the first point
        let invalid = points("l_max", vec![json!(1), json!(-2)]);
        assert_eq!(
            invalid.validate_grid(&registry).unwrap_err().to_string(),
            "invalid value of l_max"
        );

        let mixed = GridParams::Log {
            start: NamedValue::new("magnetic_field", json!(1.0)),
            end: NamedValue::new("shift", json!(2.0)),
            n: 3,
        };
        assert!(mixed.validate_grid(&registry).is_err());
    }

    #[derive(Clone, Deserialize, schemars::JsonSchema)]
    struct RootInput {
        x: f64,
        scale: f64,
    }

    #[derive(Record)]
    struct Root {
        root: f64,
    }

    /// Returns `scale √x`, nothing for `x = 0` and an error for negative `x`.
    struct RootCalc;

    impl<I> SingleCalc<I> for RootCalc {
        type Input = RootInput;
        type Data = Root;

        fn calculate(&self, _: &mut System<I>, input: &mut RootInput) -> impl IntoIterator<Item = Result<Root>> {
            let RootInput { x, scale } = *input;

            (x != 0.0).then(|| {
                anyhow::ensure!(x > 0.0, "negative x");

                Ok(Root { root: scale * x.sqrt() })
            })
        }
    }

    fn root_registry() -> ModifierRegistry<ParamsInputs, RootInput> {
        ModifierRegistry::new()
            .with("x", ModifierRecipe::set_calc(|c: &mut RootInput, x: &f64| c.x = *x))
            .with("scale", ModifierRecipe::set_calc(|c: &mut RootInput, s: &f64| c.scale = *s))
    }

    /// A row as `[x, scale, root]` and the error.
    type Row = ([Option<f64>; 3], Option<String>);

    /// Returns the rows of the part written by `worker` of `workers`, sorted by the values, and the
    /// number of failed calculations.
    fn rows(grid: serde_json::Value, worker: usize, workers: usize) -> (Vec<Row>, usize) {
        let grid: Option<GridParams> = serde_json::from_value(grid).unwrap();
        let calc = DependenceCalc::new(RootCalc, root_registry());
        let points = calc
            .points(grid.as_ref(), worker, workers, &CalculatedPoints::default())
            .unwrap();
        let (part, failed) = calc
            .write_part(
                default_toy().system,
                &RootInput { x: 9.0, scale: 1.0 },
                grid.as_ref(),
                Execution {
                    points,
                    parallelism: Parallelism::Rayon(2),
                },
                |_| Ok(()),
                |columns| Ok(PartWriter::new(Vec::new(), columns, HashMap::new())?),
            )
            .unwrap();

        let mut rows: Vec<Row> = StreamReader::try_new(part.as_slice(), None)
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                assert_eq!(row.num_rows(), 1);
                let values = ["x", "scale", "root"].map(|name| {
                    let column = row.column_by_name(name)?.as_primitive::<Float64Type>();
                    column.iter().next().unwrap()
                });
                let error = row["error"].as_string::<i32>().iter().next().unwrap();

                (values, error.map(Into::into))
            })
            .collect();
        rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        (rows, failed)
    }

    fn points(name: &str, values: &[impl serde::Serialize]) -> serde_json::Value {
        json!({ "type": "points", "name": name, "values": values })
    }

    #[test]
    fn test_named_parameters_and_points_without_result() {
        let grid =
            json!({ "type": "cartesian", "components": [points("scale", &[2.0]), points("x", &[-1.0, 0.0, 4.0, 16.0])] });
        let failed_point = ([Some(-1.0), Some(2.0), None], Some("negative x".into()));
        let expected = [
            failed_point,
            ([Some(0.0), Some(2.0), None], None),
            ([Some(4.0), Some(2.0), Some(4.0)], None),
            ([Some(16.0), Some(2.0), Some(8.0)], None),
        ];
        assert_eq!(rows(grid.clone(), 0, 1), (expected.to_vec(), 1));

        // two workers write every point once
        let [(mut first, _), (second, _)] = [0, 1].map(|worker| rows(grid.clone(), worker, 2));
        assert_eq!((first.len(), second.len()), (2, 2));
        first.extend(second);
        first.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        assert_eq!(first, expected);
    }

    /// The points of a worker are chosen before the calculated ones are left out, so that no point
    /// is lost or repeated if the workers start at different times.
    #[test]
    fn test_points_left() {
        let calc = DependenceCalc::new(RootCalc, root_registry());
        let grid = json!({ "type": "sum", "components": [points("x", &[1.0, 2.0, 3.0, 4.0]), points("scale", &[2.0])] });
        let grid: GridParams = serde_json::from_value(grid).unwrap();
        let left = |worker, workers, calculated: &[[Option<f64>; 2]]| {
            let calculated = CalculatedPoints(calculated.iter().map(|x| x.to_vec()).collect());

            calc.points(Some(&grid), worker, workers, &calculated).unwrap()
        };

        assert_eq!(left(0, 1, &[]), [0, 1, 2, 3, 4]);
        let calculated = [[Some(1.0), None], [Some(4.0), None], [None, Some(2.0)]];
        assert_eq!(left(0, 1, &calculated), [1, 2]);
        assert_eq!(left(0, 2, &calculated), [2]);
        assert_eq!(left(1, 2, &calculated), [1]);

        // the only point without a grid
        for (calculated, expected) in [(vec![], vec![0]), (vec![vec![]], vec![])] {
            assert_eq!(calc.points(None, 0, 1, &CalculatedPoints(calculated)).unwrap(), expected);
        }
    }

    /// A parameter is null at the points that do not set it, and has no column if the grid does
    /// not.
    #[test]
    fn test_unset_parameters() {
        let grid = json!({ "type": "sum", "components": [points("x", &[4.0]), points("scale", &[2.0])] });
        let expected = [([None, Some(2.0), Some(6.0)], None), ([Some(4.0), None, Some(2.0)], None)];
        assert_eq!(rows(grid, 0, 1), (expected.to_vec(), 0));

        assert_eq!(
            rows(serde_json::Value::Null, 0, 1),
            (vec![([None, None, Some(3.0)], None)], 0)
        );
    }

    /// Inputs rejected at a point give only an error there, before anything is calculated.
    #[test]
    fn test_invalid_points() {
        let builds = Arc::new(AtomicUsize::new(0));
        let validate = |inputs: &mut SystemInputs<ParamsInputs>| {
            let ParamsInputs { l_max, m_max, .. } = *inputs.handles();
            let (l_max, m_max) = (*inputs.get(l_max), *inputs.get(m_max));
            anyhow::ensure!(l_max as i32 == m_max, "l_max = {l_max}, but m_max = {m_max}");

            Ok(())
        };
        let grid = json!({ "type": "cartesian", "components": [points("l_max", &[0, 1]), points("m_max", &[0, 1])] });
        let grid: GridParams = serde_json::from_value(grid).unwrap();
        let (part, failed) = trace_dependence()
            .write_part(
                toy(Arc::clone(&builds)),
                &TraceInput::default(),
                Some(&grid),
                Execution {
                    points: (0..4).collect(),
                    parallelism: Parallelism::Rayon(2),
                },
                validate,
                |columns| Ok(PartWriter::new(Vec::new(), columns, HashMap::new())?),
            )
            .unwrap();

        let mut rows: Vec<_> = StreamReader::try_new(part.as_slice(), None)
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                let [l_max, m_max, trace] =
                    ["l_max", "m_max", "trace"].map(|name| row[name].as_primitive::<Float64Type>().iter().next().unwrap());
                let error = row["error"].as_string::<i32>().iter().next().unwrap();

                (l_max, m_max, trace, error.map(String::from))
            })
            .collect();
        rows.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // B Σ (l + 1) with B = 2, as in `test_point_modifiers`
        let expected = [
            (Some(0.0), Some(0.0), Some(2.0), None),
            (Some(0.0), Some(1.0), None, Some("l_max = 0, but m_max = 1".into())),
            (Some(1.0), Some(0.0), None, Some("l_max = 1, but m_max = 0".into())),
            (Some(1.0), Some(1.0), Some(18.0), None),
        ];
        assert_eq!(rows, expected);
        assert_eq!(failed, 2);
        // the bases of the built system, which is that of the last point, and of the first point
        assert_eq!(builds.load(Ordering::Relaxed), 2);
    }

    /// Without a grid the inputs are those of the file, which are checked before the run.
    #[test]
    fn test_no_check_without_grid() {
        let (_, failed) = trace_dependence()
            .write_part(
                default_toy().system,
                &TraceInput::default(),
                None,
                Execution {
                    points: vec![0],
                    parallelism: Parallelism::Seq,
                },
                |_| bail!("checked again"),
                |columns| Ok(PartWriter::new(Vec::new(), columns, HashMap::new())?),
            )
            .unwrap();

        assert_eq!(failed, 0);
    }

    /// The columns of parameters with a unit have their quantity.
    #[test]
    fn test_parameter_quantities() {
        let distance = ModifierRecipe::set_calc(|c: &mut RootInput, r: &Scalar<Length>| c.scale = r.is_zero().into());
        let calc = DependenceCalc::new(RootCalc, root_registry().with("distance", distance));
        let grid = json!({
            "type": "line",
            "components": [points("x", &[4.0]), { "type": "points", "name": "distance", "values": [[1.0, "nm"]] }]
        });
        let grid: GridParams = serde_json::from_value(grid).unwrap();

        let input = RootInput { x: 0.0, scale: 1.0 };
        let create = |columns| Ok(PartWriter::new(Vec::new(), columns, HashMap::new())?);
        let (part, _) = calc
            .write_part(
                default_toy().system,
                &input,
                Some(&grid),
                Execution {
                    points: vec![0],
                    parallelism: Parallelism::Seq,
                },
                |_| Ok(()),
                create,
            )
            .unwrap();

        let schema = StreamReader::try_new(part.as_slice(), None).unwrap().schema();
        let quantity = |name| schema.field_with_name(name).unwrap().metadata().get(QUANTITY_KEY).cloned();
        assert_eq!(quantity("distance"), Some("Length".into()));
        assert_eq!(quantity("x"), None);
    }

    #[test]
    #[should_panic(expected = "modifier root has the name of a result column")]
    fn test_column_name_collision() {
        let recipe = ModifierRecipe::set_calc(|c: &mut RootInput, x: &f64| c.x = *x);
        DependenceCalc::new(RootCalc, root_registry().with("root", recipe));
    }
}
