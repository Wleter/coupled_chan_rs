use std::path::PathBuf;
use std::sync::atomic::{
    AtomicUsize,
    Ordering,
};

use anyhow::{
    Context,
    Error,
    Result,
    bail,
};
use cc_qol_utils::saving::{
    DataSaver,
    FileAccess,
    JsonFormat,
};
use cc_system::System;
use indicatif::{
    ProgressBar,
    ProgressStyle,
};
use rayon::prelude::*;
use serde::{
    Deserialize,
    Serialize,
};

use crate::InputData;
use crate::grid::{
    GridParams,
    GridPoint,
};
use crate::modifier::{
    ModifierRegistry,
    Modify,
};
use crate::problem::{
    Calc,
    Problem,
    ProblemInputs,
    TypedProblemInput,
};

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields, rename = "DependenceCalcInput<{C}>")]
pub struct DependenceCalcInput<C> {
    pub save_filepath: PathBuf,
    #[serde(default = "default_file_access")]
    pub save_option: FileAccess,

    #[serde(flatten)]
    pub calc: C,
    #[serde(default)]
    pub grid: Option<GridParams>,

    #[serde(default)]
    pub parallelism: Parallelism,
}

fn default_file_access() -> FileAccess {
    FileAccess::Append
}

#[derive(Clone, Copy, Debug, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum Parallelism {
    Rayon(usize),
    Seq,
}

impl Default for Parallelism {
    fn default() -> Self {
        Parallelism::Rayon(rayon::current_num_threads())
    }
}

/// A calculation at one point: one evaluation on a system with inputs `I`.
pub trait SingleCalc<I>: Send + Sync {
    type Input: InputData;
    type Data: Send + Sync + 'static;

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
pub struct DependenceCalc<I, S: SingleCalc<I>> {
    single_calc: S,
    registry: ModifierRegistry<I, S::Input>,
}

impl<I, S: SingleCalc<I>> DependenceCalc<I, S> {
    /// Creates the calculation of `single_calc` with grid values from the modifiers of
    /// `registry`.
    pub fn new(single_calc: S, registry: ModifierRegistry<I, S::Input>) -> Self {
        Self { single_calc, registry }
    }
}

impl<I: Clone, S: SingleCalc<I>> DependenceCalc<I, S> {
    /// Evaluates the single calculation on copies of `system` and `input` with `modifiers`
    /// applied, passing each result to `save`.
    ///
    /// # Errors
    ///
    /// Returns the first error of `save`, after which no further result is calculated.
    fn evaluate(
        &self,
        system: &System<I>,
        input: &S::Input,
        modifiers: &[Box<dyn Modify<I, S::Input>>],
        save: impl FnMut(Result<S::Data>) -> Result<()>,
    ) -> Result<()> {
        let mut system = system.clone();
        let mut input = input.clone();

        let mut inputs = system.inputs_mut();
        for modifier in modifiers {
            modifier.apply(&mut inputs, &mut input);
        }

        self.single_calc
            .calculate(&mut system, &mut input)
            .into_iter()
            .try_for_each(save)
    }

    /// Runs the calculation at the points of `grid` that belong to the worker, or once without a
    /// grid, and passes the index of the point (0 without a grid), the point and each of its
    /// results to `save`, in arbitrary order.
    ///
    /// Errors of single results are also printed, and do not stop the others. Returns their number.
    ///
    /// # Errors
    ///
    /// Returns an error if a grid point is invalid or `save` fails, without calculating the
    /// remaining points.
    pub(crate) fn scan(
        &self,
        mut system: System<I>,
        calc: &S::Input,
        grid: Option<&GridParams>,
        execution: Execution,
        save: impl Fn(usize, &GridPoint<dyn Modify<I, S::Input>>, Result<S::Data, &Error>) -> Result<()> + Sync,
    ) -> Result<usize>
    where
        System<I>: Send,
    {
        system.compute_outputs();

        let failed = AtomicUsize::new(0);
        let evaluate = |system: &System<I>, index, point: &GridPoint<_>| {
            self.evaluate(system, calc, &point.modifiers, |result| match result {
                Ok(data) => save(index, point, Ok(data)),
                Err(error) => {
                    eprintln!("error at point {index} {:?}: {error:#}", point.numbers);
                    failed.fetch_add(1, Ordering::Relaxed);

                    save(index, point, Err(&error))
                }
            })
        };

        if let Some(grid) = grid {
            let indices: Vec<usize> = (0..grid.size()).skip(execution.worker).step_by(execution.workers).collect();

            // each split of the indices gets a copy of `system`, which `evaluate` copies again per
            // point, so that the split's copy stays at the built state
            ParallelExecutor::new(system)
                .with_parallelism(execution.parallelism)
                .par_execute(indices, |system, index| {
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

    /// Checks the values of the grid and the input of the single calculation.
    pub(crate) fn validate(&self, grid: Option<&GridParams>, calc: &S::Input) -> Result<()> {
        if let Some(grid) = grid {
            grid.validate_grid(&self.registry)?;
        }

        self.single_calc.validate_input(calc)
    }
}

impl<P, S> Calc<P> for DependenceCalc<ProblemInputs<P>, S>
where
    P: Problem,
    S: SingleCalc<ProblemInputs<P>, Data: Serialize>,
{
    type Input = DependenceCalcInput<S::Input>;

    fn validate_input(&self, input: &Self::Input) -> Result<()> {
        self.validate(input.grid.as_ref(), &input.calc)
    }

    fn run(&self, input: TypedProblemInput<P::BasisRecipe, P::Params, Self::Input>) -> Result<()> {
        let execution = input.execution(input.calc_parameters.parallelism);
        let DependenceCalcInput {
            save_filepath,
            save_option,
            calc,
            grid,
            parallelism: _,
        } = input.calc_parameters;
        let save_filepath = save_filepath.to_string_lossy();
        let system = P::system(input.basis_recipe, input.parameters);

        let failed = if let Some(grid) = &grid {
            let saver = DataSaver::new(&save_filepath, JsonFormat, save_option)?;

            self.scan(system, &calc, Some(grid), execution, |index, point, result| {
                if let Ok(data) = result {
                    saver.send(DependenceData {
                        index,
                        parameter: point.numbers.clone(),
                        data,
                    });
                }

                Ok(())
            })?
        } else {
            let saver = DataSaver::new(&save_filepath, JsonFormat, save_option)?;

            self.scan(system, &calc, None, execution, |_, _, result| {
                if let Ok(data) = result {
                    saver.send(data);
                }

                Ok(())
            })?
        };

        check_failed(failed)
    }
}

/// How the points of a grid are distributed: every `workers`-th point from `worker` on, over the
/// threads of `parallelism`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Execution {
    pub(crate) parallelism: Parallelism,
    pub(crate) worker: usize,
    pub(crate) workers: usize,
}

/// Returns an error if any calculation of a scan failed.
pub(crate) fn check_failed(failed: usize) -> Result<()> {
    if failed > 0 {
        bail!("{failed} calculations failed, all others were saved");
    }

    Ok(())
}

#[derive(Clone, Debug, Serialize)]
pub struct DependenceData<P, D> {
    pub index: usize,
    pub parameter: P,
    pub data: D,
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
    use std::sync::Arc;
    use std::sync::atomic::{
        AtomicUsize,
        Ordering,
    };

    use serde::Deserialize;
    use serde_json::json;

    use super::*;
    use crate::grid::{
        GridParams,
        NamedValue,
    };
    use crate::modifier::{
        ModifierLookup,
        ModifierRecipe,
    };
    use crate::toy::{
        Params,
        ParamsInputs,
    };

    /// The toy system ([`crate::toy`]), whose asymptotic trace is `B Σ (l + 1)`.
    fn toy(builds: Arc<AtomicUsize>) -> System<ParamsInputs> {
        crate::toy::toy(Params::default(), builds).system
    }

    #[derive(Clone, Default, Deserialize, schemars::JsonSchema)]
    struct TraceInput {
        shift: f64,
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
        calc.evaluate(system, &TraceInput::default(), &modifiers, |data| {
            results.push(data?);
            Ok(())
        })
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
}
