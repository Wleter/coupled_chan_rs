use anyhow::{
    Context,
    Result,
};
use cc_qol_utils::saving::{
    DataSaver,
    JsonFormat,
};
use cc_system::graph::System;
use serde::Serialize;

use crate::InputData;
use crate::calculations::dependence::{
    DependenceCalcInput,
    DependenceData,
    ParallelExecutor,
};
use crate::graph::modifier::{
    ModifierRegistry,
    Modify,
};
use crate::graph::problem::{
    Calc,
    Problem,
    ProblemInputs,
};
use crate::problems::TypedProblemInput;

/// A calculation at one point: one evaluation on a system with inputs `I`.
pub trait SingleCalc<I>: Send + Sync {
    type Input: InputData;
    type Data: Serialize + Send + Sync + 'static;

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
    /// Errors of single results are printed and the last one is returned, after all results
    /// were evaluated.
    fn evaluate(
        &self,
        system: &System<I>,
        input: &S::Input,
        modifiers: &[Box<dyn Modify<I, S::Input>>],
        mut save: impl FnMut(S::Data),
    ) -> Result<()> {
        let mut system = system.clone();
        let mut input = input.clone();

        let mut inputs = system.inputs_mut();
        for modifier in modifiers {
            modifier.apply(&mut inputs, &mut input);
        }

        let mut result = Ok(());
        for data in self.single_calc.calculate(&mut system, &mut input) {
            match data {
                Ok(data) => save(data),
                Err(err) => {
                    eprintln!("{err}");
                    result = Err(err);
                }
            }
        }

        result
    }
}

impl<P, S> Calc<P> for DependenceCalc<ProblemInputs<P>, S>
where
    P: Problem,
    S: SingleCalc<ProblemInputs<P>>,
{
    type Input = DependenceCalcInput<S::Input>;

    fn validate_input(&self, input: &Self::Input) -> Result<()> {
        if let Some(grid) = &input.grid {
            grid.validate_grid(&self.registry)?;
        }

        self.single_calc.validate_input(&input.calc)
    }

    fn run(&self, input: TypedProblemInput<P::BasisRecipe, P::Params, Self::Input>) -> Result<()> {
        let DependenceCalcInput {
            save_filepath,
            save_option,
            calc,
            grid,
            parallelism,
        } = input.calc_parameters;
        let save_filepath = save_filepath.to_string_lossy();

        let mut system = P::system(input.basis_recipe, input.parameters);
        system.compute_outputs();

        let Some(grid) = grid else {
            let saver = DataSaver::new(&save_filepath, JsonFormat, save_option)?;
            return self.evaluate(&system, &calc, &[], |data| saver.send(data));
        };

        let saver = DataSaver::new(&save_filepath, JsonFormat, save_option)?;
        let indices: Vec<usize> = (0..grid.size()).skip(input.worker).step_by(input.workers).collect();

        // each split of the indices gets a copy of `system`, which `evaluate` copies again per
        // point, so that the split's copy stays at the built state
        ParallelExecutor::new(system)
            .with_parallelism(parallelism)
            .par_execute(indices, |system, index| {
                let point = grid
                    .get(index, &self.registry)
                    .with_context(|| format!("grid point {index}"))?;

                self.evaluate(system, &calc, &point.modifiers, |data| {
                    saver.send(DependenceData {
                        index,
                        parameter: point.numbers.clone(),
                        data,
                    })
                })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{
        AtomicUsize,
        Ordering,
    };

    use cc_system::graph::{
        Channels,
        GraphBuilder,
        GraphParameters,
        SystemBuilder,
        derived,
    };
    use hilbert_space::factor_diag_mel;
    use hilbert_space::factor_space::FactorSpace;
    use serde::Deserialize;
    use serde_json::json;

    use super::*;
    use crate::calculations::dependence::{
        GridParams,
        ModifierLookup,
        NamedValue,
    };
    use crate::graph::modifier::ModifierRecipe;

    #[derive(GraphParameters)]
    struct Params {
        l_max: u32,
        m_max: i32,
        b_field: f64,
    }

    /// A system of states `|l m⟩` with `l ≤ l_max` and `|m| ≤ m_max`, blocked by `l`, with the
    /// asymptotic term `B (l + 1)`; `builds` counts the constructions of its basis.
    fn toy(builds: Arc<AtomicUsize>) -> System<ParamsInputs> {
        let mut space = FactorSpace::new();
        let l = space.push_factor(vec![0_u32, 1, 2]);
        let m = space.push_factor(vec![-1_i32, 0, 1]);
        let space = Arc::new(space);

        let params = Params {
            l_max: 1,
            m_max: 1,
            b_field: 2.0,
        };
        let mut graph = GraphBuilder::new();
        let inputs = params.add_inputs(&mut graph);
        let ParamsInputs { l_max, m_max, b_field } = inputs;

        let basis = derived!(graph, no_eq, |l_max, m_max| {
            builds.fetch_add(1, Ordering::Relaxed);
            space.select(|s| s[l] <= *l_max && s[m].abs() <= *m_max, |s| s[l])
        });
        let channels = derived!(graph, |basis| Channels::of_basis(&basis, |&l| l));
        let blocks = derived!(graph, no_eq, |channels, basis| {
            channels.angular_blocks(factor_diag_mel!([l], |[l]| (l + 1) as f64).assemble_blocks(&basis))
        });
        let red_mass = graph.input(1.0);

        let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
        builder.asymptotic_term("rotation", b_field, blocks);

        builder.build()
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
        calc.evaluate(system, &TraceInput::default(), &modifiers, |data| results.push(data))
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
