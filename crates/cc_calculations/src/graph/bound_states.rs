use anyhow::{
    Context,
    Result,
};
use cc_system::Coupling;
use cc_system::graph::System;
use coupled_chan::bound::{
    BoundSearch,
    BoundSetup,
};
use coupled_chan::coupling::CollisionWMatrix;
use serde_json::Number;
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
};

use crate::calculations::bound_states::{
    BoundSearchSettings,
    BoundStateCalcInput,
    BoundStateData,
    RegionParams,
    StateOutputs,
    locate_states,
};
use crate::calculations::dependence::{
    GridModifier,
    ModifierLookup,
    NamedValue,
};
use crate::calculations::resonances::{
    ResonancesData,
    ResonancesInput,
    refine_resonance,
};
use crate::calculations::scattering::CoupledChanPropagator;
use crate::graph::calculations::{
    ScatteringCalc,
    collision_w_matrix,
};
use crate::graph::dependence::SingleCalc;
use crate::graph::modifier::{
    ModifierRecipe,
    ModifierRegistry,
    Modify,
};

/// The bound states: the values of the dependant parameter (a system or calculation input) at
/// which a bound state lies, located by node count ([`coupled_chan::bound`]).
///
/// The dependant is set with the modifiers of the search registry; the region and the
/// propagators are built once from the input before the search, so a dependant changing them has
/// no effect.
pub struct BoundStatesCalc<I> {
    registry: ModifierRegistry<I, BoundStateCalcInput>,
}

impl<I> BoundStatesCalc<I> {
    /// Creates the calculation with the dependant parameters of `registry`.
    pub fn new(registry: ModifierRegistry<I, BoundStateCalcInput>) -> Self {
        Self { registry }
    }
}

impl<I> SingleCalc<I> for BoundStatesCalc<I> {
    type Input = BoundStateCalcInput;
    type Data = BoundStateData;

    fn validate_input(&self, input: &BoundStateCalcInput) -> Result<()> {
        input.setup()?;
        DependantSearch::new(&self.registry, &input.dependant, &input.search)?;

        Ok(())
    }

    /// Locates the bound states lazily, one per item. If the input is invalid, the only item is the
    /// error.
    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut BoundStateCalcInput,
    ) -> impl IntoIterator<Item = Result<BoundStateData>> {
        let outputs = StateOutputs::of(input);
        let prepared = input.setup().and_then(|setup| {
            let dependant = DependantSearch::new(&self.registry, &input.dependant, &input.search)?;
            let evaluator = Evaluator {
                system,
                input,
                modifier: dependant.modifier,
                setup,
            };

            Ok((dependant.search, evaluator))
        });

        locate_states(
            prepared,
            |evaluator, p| {
                let w_matrix =
                    (evaluator.w_matrix(p)).expect("the dependant accepts the searched values, checked before the search");
                evaluator.setup.mismatch(&w_matrix)
            },
            move |evaluator, state| {
                outputs.data(state, || {
                    let w_matrix = evaluator.w_matrix(state.parameter)?;
                    Ok(evaluator.setup.wave_function(&w_matrix, state.nodes))
                })
            },
        )
    }
}

/// The resonances in the dependant parameter of the bound-state input: its bound states (at the
/// collision energy), each refined by fitting the scattering length near it
/// ([`refine_resonance`]).
///
/// The scattering input is separate from the bound-state input, so the dependant affects the
/// scattering only if it is a system input.
pub struct ResonancesCalc<I> {
    bound: BoundStatesCalc<I>,
}

impl<I> ResonancesCalc<I> {
    /// Creates the calculation locating the bound states with `bound`.
    pub fn new(bound: BoundStatesCalc<I>) -> Self {
        Self { bound }
    }
}

impl<I> SingleCalc<I> for ResonancesCalc<I> {
    type Input = ResonancesInput;
    type Data = ResonancesData;

    fn validate_input(&self, input: &ResonancesInput) -> Result<()> {
        self.bound.validate_input(&input.bound_input)
    }

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut ResonancesInput,
    ) -> impl IntoIterator<Item = Result<ResonancesData>> {
        let states: Vec<Result<BoundStateData>> =
            (self.bound).calculate(system, &mut input.bound_input).into_iter().collect();

        let bound_input = &input.bound_input;
        let mut dependant = match DependantSearch::new(&self.bound.registry, &bound_input.dependant, &bound_input.search) {
            Ok(dependant) => dependant,
            Err(error) => return vec![Err(error)],
        };
        let fit = input.fit();

        (states.into_iter())
            .map(|state| {
                refine_resonance(fit, state?.parameter, dependant.tolerance, |p| {
                    set_parameter(&mut *dependant.modifier, p)?;
                    dependant.modifier.apply(&mut system.inputs_mut(), &mut input.bound_input);

                    let data = (ScatteringCalc
                        .calculate(system, &mut input.scattering_input)
                        .into_iter()
                        .next())
                    .expect("the scattering calculation has one result")?;
                    Ok(data.s_length)
                })
            })
            .collect()
    }
}

/// The search over the range of the dependant parameter of a bound-state input `C`, with the
/// modifier setting the parameter.
pub(crate) struct DependantSearch<I, C> {
    pub search: BoundSearch,
    pub modifier: Box<dyn Modify<I, C>>,
    /// The tolerance of the search, `|err|` of the dependant.
    pub tolerance: f64,
}

impl<I, C> DependantSearch<I, C> {
    /// Returns the search between the `min` and `max` values of `dependant`, to within `|err|`,
    /// with the search settings `settings`, and the modifier created from `err`.
    ///
    /// The modifier is set once to the middle of the range, so that a dependant which cannot take
    /// the searched values (an integer, or a scalar whose unit cannot be resolved) is an error
    /// here and not during the search.
    ///
    /// # Errors
    ///
    /// Returns an error if the dependant fields name different parameters, the parameter is not in
    /// `registry` or does not take the searched values, or the search settings are invalid.
    pub fn new(registry: &ModifierRegistry<I, C>, dependant: &RegionParams, settings: &BoundSearchSettings) -> Result<Self> {
        anyhow::ensure!(
            dependant.is_compatible(),
            "bound-state dependant names different parameters: {}, {}, {}",
            dependant.min.name,
            dependant.max.name,
            dependant.err.name
        );

        let value = |bound: &NamedValue| -> Result<f64> {
            let modifier = registry.create(&bound.name, bound.value.clone())?;
            modifier.as_number()?.as_f64().context("expected a floating point number")
        };
        let range = [value(&dependant.min)?, value(&dependant.max)?];
        let tolerance = value(&dependant.err)?.abs();

        let mut modifier = registry.create(&dependant.err.name, dependant.err.value.clone())?;
        set_parameter(&mut *modifier, 0.5 * (range[0] + range[1]))
            .with_context(|| format!("dependant {} cannot take the searched values", dependant.err.name))?;

        Ok(Self {
            search: settings.search(range, tolerance)?,
            modifier,
            tolerance,
        })
    }
}

/// Sets `modifier` to the value `parameter`.
pub(crate) fn set_parameter<M: GridModifier + ?Sized>(modifier: &mut M, parameter: f64) -> Result<()> {
    let number = Number::from_f64(parameter).with_context(|| format!("non-finite parameter {parameter}"))?;

    modifier.set_number(number)
}

/// The context of [`BoundStatesCalc::calculate`]: sets the dependant and builds `W` for it.
struct Evaluator<'s, 'i, I> {
    system: &'s mut System<I>,
    input: &'i mut BoundStateCalcInput,
    modifier: Box<dyn Modify<I, BoundStateCalcInput>>,
    setup: BoundSetup<CoupledChanPropagator>,
}

impl<I> Evaluator<'_, '_, I> {
    /// Returns `W` with the dependant set to `parameter`.
    fn w_matrix(&mut self, parameter: f64) -> Result<CollisionWMatrix<Coupling>> {
        set_parameter(&mut *self.modifier, parameter)?;
        self.modifier.apply(&mut self.system.inputs_mut(), self.input);

        let energy = atomic_units::units_converter().scalar_value(&self.input.energy);
        Ok(collision_w_matrix(self.system, energy, self.input.entrance))
    }
}

/// Grid modifiers of the bound-state input: `energy`, `r_min`, `r_match`, `r_max` and
/// `step_scaling` (scales the steps of both propagators).
pub fn bound_states_mods<I: 'static>() -> ModifierRegistry<I, BoundStateCalcInput> {
    bound_states_search_mods()
        .with(
            "r_min",
            ModifierRecipe::set_calc(|c: &mut BoundStateCalcInput, r: &Scalar<Length>| c.r_min = r.clone()),
        )
        .with(
            "r_match",
            ModifierRecipe::set_calc(|c: &mut BoundStateCalcInput, r: &Scalar<Length>| c.r_match = r.clone()),
        )
        .with(
            "r_max",
            ModifierRecipe::set_calc(|c: &mut BoundStateCalcInput, r: &Scalar<Length>| c.r_max = r.clone()),
        )
        .with(
            "step_scaling",
            ModifierRecipe::set_calc(|c: &mut BoundStateCalcInput, s: &f64| {
                c.propagator.scale_step(*s);
                if let Some(propagator) = &mut c.propagator_in {
                    propagator.scale_step(*s);
                }
            }),
        )
}

/// Dependant modifiers of the bound-state input that are not system inputs: `energy`.
pub fn bound_states_search_mods<I: 'static>() -> ModifierRegistry<I, BoundStateCalcInput> {
    ModifierRegistry::new().with(
        "energy",
        ModifierRecipe::set_calc(|c: &mut BoundStateCalcInput, e: &Scalar<Energy>| c.energy = e.clone()),
    )
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use cc_math_utils::assert_approx_eq;
    use hilbert_space::faer::Side;
    use serde_json::json;

    use super::*;
    use crate::calculations::bound_states::BoundSearchMethod;
    use crate::graph::toy::{
        Params,
        ParamsInputs,
        Toy,
        flip,
        toy,
        well,
    };

    const R_MIN: f64 = 1.0;
    const LENGTH: f64 = 2.0;
    const DR: f64 = 1e-3;

    /// The toy system with `l = 0` only: three channels `m = -1, 0, 1` with the constant
    /// `W = 2μ (E + E_0 - H)`, `H = B + mixing · flip + depth · well` and `E_0` the lowest
    /// asymptotic level.
    fn box_toy() -> Toy {
        let params = Params {
            l_max: 0,
            ..Params::default()
        };

        toy(params, Arc::new(AtomicUsize::new(0)))
    }

    /// Returns the eigenvalues and eigenvectors of `H - E_0` of [`box_toy`] with `depth`.
    fn levels(toy: &mut Toy, depth: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
        let params = Params::default();
        let basis = toy.system.get(toy.basis);
        let flip = flip(toy.m).assemble(&basis);
        let well = well(toy.m).assemble(&basis);
        let threshold = (params.b_field * hilbert_space::faer::Mat::<f64>::identity(3, 3) + params.mixing * &flip)
            .self_adjoint_eigenvalues(Side::Lower)
            .unwrap()[0];
        let hamiltonian =
            params.b_field * hilbert_space::faer::Mat::<f64>::identity(3, 3) + params.mixing * flip + depth * well;

        let eigen = hamiltonian.self_adjoint_eigen(Side::Lower).unwrap();
        let values = (0..3).map(|i| eigen.S()[i] - threshold).collect();
        let vectors = (0..3).map(|j| (0..3).map(|i| eigen.U()[(i, j)]).collect()).collect();

        (values, vectors)
    }

    /// The input of a search over `dependant` from `min` to `max` in the box `[R_MIN, R_MIN +
    /// LENGTH]` with `psi' = 0` at both ends.
    fn box_input(dependant: &str, [min, max, err]: [serde_json::Value; 3], energy: f64) -> BoundStateCalcInput {
        let free = json!({ "type": "set", "value": [1.0, "bohr^(-1/2)"], "derivative": [0.0, "bohr^(-3/2)"] });
        let step = json!({ "type": "fixed", "dr": [DR, "bohr"] });

        serde_json::from_value(json!({
            "energy": [energy, "au"],
            "dependant": {
                "min": { dependant: min },
                "max": { dependant: max },
                "err": { dependant: err },
            },
            "boundaries": [free, free],
            "r_min": [R_MIN, "bohr"],
            "r_match": [R_MIN + 0.4 * LENGTH, "bohr"],
            "r_max": [R_MIN + LENGTH, "bohr"],
            "propagator": { "type": "johnson_log_deriv", "step": step },
            "get_occupations": true,
        }))
        .unwrap()
    }

    fn calc() -> BoundStatesCalc<ParamsInputs> {
        let registry = bound_states_search_mods().with("depth", ModifierRecipe::set_input(|i: &ParamsInputs| i.depth));

        BoundStatesCalc::new(registry)
    }

    /// The states of the box over the energy are `ε_j + (n π / L)² / 2μ`, with `ε_j` the levels of
    /// the constant `H`; the `n = 0` states are constant vectors, with the occupations of the
    /// eigenvectors of `H`.
    ///
    /// The Johnson steps of `dr = 1e-3` give energy errors up to `1.4e-11` absolute, `5.4e-11`
    /// relative (`~1e-14` for the constant `n = 0` states), and occupation errors up to `7e-14`.
    #[test]
    fn test_box_states_over_energy() {
        let mut toy = box_toy();
        let red_mass = Params::default().red_mass;
        let (levels, vectors) = levels(&mut toy, Params::default().depth);

        let range = [-5.0, 5.0];
        let mut expected: Vec<(f64, Option<usize>)> = (0..10)
            .flat_map(|n| {
                let kinetic = (n as f64 * PI / LENGTH).powi(2) / (2.0 * red_mass);
                levels
                    .iter()
                    .enumerate()
                    .map(move |(j, level)| (level + kinetic, (n == 0).then_some(j)))
            })
            .filter(|(e, _)| (range[0]..range[1]).contains(e))
            .collect();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut input = box_input(
            "energy",
            [json!([range[0], "au"]), json!([range[1], "au"]), json!([1e-12, "au"])],
            0.0,
        );
        // the states with 8 and 9 nodes are 2e-3 apart, where the channels' matching eigenvalues
        // cross; Brent's method needs more than the default 30 iterations there (MATH-4)
        input.search.search_method = BoundSearchMethod::Brent(100);
        let states: Vec<BoundStateData> = calc()
            .calculate(&mut toy.system, &mut input)
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();

        assert_eq!(states.len(), expected.len());
        for (state, &(energy, constant)) in states.iter().zip(&expected) {
            assert_approx_eq!(state.parameter, energy, 1e-10, "n = {}", state.nodes);

            if let Some(j) = constant {
                let occupations: Vec<f64> = vectors[j].iter().map(|x| x * x).collect();
                assert_approx_eq!(iter => state.occupations.as_ref().unwrap(), occupations, 1e-12, "n = {}", state.nodes);
            }
        }
    }

    /// A search over a system input: at the energy of a state for `depth = -3`, the search over
    /// the depth finds `-3` again.
    #[test]
    fn test_box_states_over_depth() {
        let mut toy = box_toy();
        let depth = Params::default().depth;
        let (levels, _) = levels(&mut toy, depth);
        let energy = levels[1];

        let mut input = box_input("depth", [json!(-3.5), json!(-2.5), json!(1e-12)], energy);
        let states: Vec<BoundStateData> = calc()
            .calculate(&mut toy.system, &mut input)
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();

        // the only state in the range (the depth error is `4e-15`)
        assert_eq!(states.len(), 1);
        assert_approx_eq!(states[0].parameter, depth, 1e-12);
    }

    #[test]
    fn test_invalid_dependant() {
        let calc = calc();
        let input = |dependant| box_input(dependant, [json!(0.0), json!(1.0), json!(1e-6)], 0.0);

        let unknown = calc.validate_input(&input("mass")).unwrap_err();
        assert!(unknown.to_string().starts_with("unknown dependence type mass"), "{unknown}");

        let mut mixed = input("depth");
        mixed.dependant.err = NamedValue::new("energy", json!([1e-6, "au"]));
        assert!(calc.validate_input(&mixed).is_err());

        // a calculation with an invalid input yields only the error
        let mut toy = box_toy();
        let mut results: Vec<_> = calc.calculate(&mut toy.system, &mut mixed).into_iter().collect();
        assert_eq!(results.len(), 1);
        assert!(results.pop().unwrap().is_err());
    }
}
