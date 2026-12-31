//! Calculations of systems with one channel, on the single-channel propagators.
//!
//! The channel's `W(r) = 2μ (E − V(r)) − l(l + 1)/r²` ([`collision_w_function`]) has the
//! potential `V(r) = Σ_k m_k V_k(r)` of the radial terms (masking element `m_k`, curve `V_k`), the
//! orbital angular momentum `l` of the channel and the reduced mass of the system; the energy `E`
//! is measured from the channel's threshold, so the asymptotic terms do not enter.

use anyhow::{
    Result,
    ensure,
};
use cc_system::System;
use coupled_chan::cc_propagator::{
    Boundary as PropagationBoundary,
    Direction,
};
use coupled_chan::scaled::Scaled;
use coupled_chan::single_chan::airy::AiryMethod;
use coupled_chan::single_chan::bound::{
    BoundSetup,
    WaveFunction,
};
use coupled_chan::single_chan::log_derivative::LogDerivativeMethod;
use coupled_chan::single_chan::s_matrix::SValue;
use coupled_chan::single_chan::{
    SingleChanLogDerivMethod,
    SingleChanLogDerivPropagator,
    WFunction,
};
use coupled_chan::{
    CollisionWFunction,
    Composite,
    DynInteraction,
};
use hilbert_space::faer::complex::Complex64;
use schemars::{
    JsonSchema,
    Schema,
    SchemaGenerator,
};
use serde::Deserialize;
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
};

use crate::calculations::bound_states::{
    BoundSearchSettings,
    DependantSearch,
    RegionParams,
    WaveFunctionSettings,
    bound_region,
    locate_states,
    set_parameter,
};
use crate::calculations::levels::EnergyLevelsData;
use crate::calculations::scattering::{
    Boundary,
    ConstRefStep,
    LinearRefStep,
};
use crate::dependence::SingleCalc;
use crate::modifier::{
    ModifierRecipe,
    ModifierRegistry,
    Modify,
};
use crate::parameter_schema::name_searched_parameters;
use crate::record::Record;

/// The potential of a single-channel system: the radial terms' curves scaled by their masking
/// elements.
pub type ChannelPotential = Composite<Scaled<DynInteraction>>;

/// Returns the W function of the one channel of `system` at the collision energy `energy` (atomic
/// units) above its threshold.
///
/// # Errors
///
/// Returns an error if the system does not have exactly one channel.
pub fn collision_w_function<I>(system: &mut System<I>, energy: f64) -> Result<CollisionWFunction<ChannelPotential>> {
    let channels = system.channels();
    ensure!(
        channels.size() == 1,
        "a single-channel calculation needs a system with one channel, not {}",
        channels.size()
    );

    let potential = (system.radial_terms().iter())
        .map(|term| Scaled {
            scaling: term.masking[(0, 0)],
            interaction: term.curve.clone(),
        })
        .collect();

    Ok(CollisionWFunction::new(
        Composite::new(potential),
        system.red_mass(),
        energy,
        channels.l()[0],
    ))
}

/// A single-channel log-derivative propagator.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
pub enum SingleChanPropagator {
    /// The log-derivative method of Johnson.
    JohnsonLogDeriv {
        /// How the step length is chosen.
        step: ConstRefStep,
    },
    /// The log-derivative method with a linear reference potential, suited for long steps at long
    /// range.
    AiryLogDeriv {
        /// How the step length is chosen.
        step: LinearRefStep,
    },
}

impl SingleChanLogDerivMethod for SingleChanPropagator {
    fn propagator<'a, W: WFunction>(
        &self,
        boundary: PropagationBoundary<f64>,
        w: &'a W,
    ) -> Box<dyn SingleChanLogDerivPropagator<'a> + 'a> {
        match self {
            SingleChanPropagator::JohnsonLogDeriv { step } => {
                LogDerivativeMethod { step: step.get_step() }.propagator(boundary, w)
            }
            SingleChanPropagator::AiryLogDeriv { step } => AiryMethod { step: step.get_step() }.propagator(boundary, w),
        }
    }
}

impl SingleChanPropagator {
    /// Scales the propagation steps by `scaling`.
    pub fn scale_step(&mut self, scaling: f64) {
        match self {
            SingleChanPropagator::JohnsonLogDeriv { step } => step.scale_step(scaling),
            SingleChanPropagator::AiryLogDeriv { step } => step.scale_step(scaling),
        }
    }
}

/// The input of [`PotentialValuesCalc`].
#[derive(Clone, Debug, Default, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
#[serde(default)]
pub struct PotentialInput {
    /// The distance at which the potential is calculated, usually set by the grid.
    pub distance: Scalar<Length>,
}

/// The effective potential `V(r) + l(l + 1)/2μr²` of the channel at a distance, as a one-element
/// list.
pub struct PotentialValuesCalc;

impl<I> SingleCalc<I> for PotentialValuesCalc {
    type Input = PotentialInput;
    type Data = EnergyLevelsData;

    fn calculate(&self, system: &mut System<I>, input: &mut PotentialInput) -> impl IntoIterator<Item = Result<Self::Data>> {
        let r = atomic_units::units_converter().scalar_value(&input.distance);
        let value = collision_w_function(system, 0.0).map(|w_function| EnergyLevelsData {
            energies: vec![w_function.value(r) / (-2.0 * system.red_mass())],
        });

        [value]
    }
}

/// Modifiers of the potential input: `distance`.
pub fn potential_mods<I: 'static>() -> ModifierRegistry<I, PotentialInput> {
    ModifierRegistry::new().with(
        "distance",
        ModifierRecipe::set_calc(|c: &mut PotentialInput, d: &Scalar<Length>| c.distance = d.clone()),
    )
}

/// The input of [`SingleChanScatteringCalc`].
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SingleChanScatteringInput {
    /// The collision energy above the threshold of the channel.
    pub energy: Scalar<Energy>,

    /// The distance where the propagation starts.
    pub r_min: Scalar<Length>,
    /// The distance where the solution is matched to that of free particles, where the potential is
    /// negligible.
    pub r_max: Scalar<Length>,
    /// The boundary condition at `r_min`.
    #[serde(default)]
    pub boundary: Boundary,

    /// The propagator from `r_min` to `r_max`.
    pub propagator: SingleChanPropagator,
}

/// The S-matrix element of a single-channel collision and the quantities derived from it.
#[derive(Debug, Clone, Copy, Record)]
pub struct SValueData {
    pub s_value: Complex64,
    pub momentum: f64,
    #[record(quantity = Length)]
    pub s_length: f64,
    pub cross_section: f64,
}

/// The S-matrix element of the channel, propagated outwards from `r_min` to `r_max`.
pub struct SingleChanScatteringCalc;

impl<I> SingleCalc<I> for SingleChanScatteringCalc {
    type Input = SingleChanScatteringInput;
    type Data = SValueData;

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut SingleChanScatteringInput,
    ) -> impl IntoIterator<Item = Result<SValueData>> {
        let converter = atomic_units::units_converter();
        let data = collision_w_function(system, converter.scalar_value(&input.energy)).map(|w_function| {
            let r_min = converter.scalar_value(&input.r_min);
            let r_max = converter.scalar_value(&input.r_max);
            let boundary = (input.boundary.condition()).single_channel_boundary(r_min, Direction::Outwards, &w_function);

            let mut propagator = input.propagator.propagator(boundary, &w_function);
            let s_value = SValue::from_log_deriv(propagator.propagate_to(r_max), &w_function);

            SValueData {
                s_value: s_value.value,
                momentum: s_value.momentum,
                s_length: s_value.scattering_length().re,
                cross_section: s_value.elastic_cross_sect(),
            }
        });

        [data]
    }
}

/// Modifiers of the single-channel scattering input: `energy`, `r_min`, `r_max` and
/// `step_scaling` (scales the propagation steps).
pub fn single_chan_scattering_mods<I: 'static>() -> ModifierRegistry<I, SingleChanScatteringInput> {
    ModifierRegistry::new()
        .with(
            "energy",
            ModifierRecipe::set_calc(|c: &mut SingleChanScatteringInput, e: &Scalar<Energy>| c.energy = e.clone()),
        )
        .with(
            "r_min",
            ModifierRecipe::set_calc(|c: &mut SingleChanScatteringInput, r: &Scalar<Length>| c.r_min = r.clone()),
        )
        .with(
            "r_max",
            ModifierRecipe::set_calc(|c: &mut SingleChanScatteringInput, r: &Scalar<Length>| c.r_max = r.clone()),
        )
        .with(
            "step_scaling",
            ModifierRecipe::set_calc(|c: &mut SingleChanScatteringInput, s: &f64| c.propagator.scale_step(*s)),
        )
}

/// The input of [`SingleChanBoundStatesCalc`].
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct SingleChanBoundInput {
    /// The energy relative to the threshold of the channel, negative below it. A search over the
    /// energy replaces it.
    #[serde(default)]
    pub energy: Scalar<Energy>,

    /// The parameter whose values with a bound state are searched for, e.g. the energy or a
    /// magnetic field.
    pub dependant: RegionParams,

    /// The boundary conditions at `r_min` and at `r_max`.
    #[serde(default)]
    pub boundaries: (Boundary, Boundary),
    /// The distance where the outward propagation starts.
    pub r_min: Scalar<Length>,
    /// The distance where the outward and the inward solution are matched.
    pub r_match: Scalar<Length>,
    /// The distance where the inward propagation starts.
    pub r_max: Scalar<Length>,

    /// The propagator outwards, and inwards unless `propagator_in` is given.
    pub propagator: SingleChanPropagator,
    /// The propagator inwards.
    #[serde(default)]
    pub propagator_in: Option<SingleChanPropagator>,

    #[serde(flatten)]
    pub wave_function: WaveFunctionSettings,

    #[serde(flatten)]
    pub search: BoundSearchSettings,
}

impl SingleChanBoundInput {
    /// Returns the matching setup: the region in atomic units, `propagator` outwards and
    /// `propagator_in` (or `propagator`) inwards.
    ///
    /// # Errors
    ///
    /// Returns an error if the radii are not finite and increasing.
    pub fn setup(&self) -> Result<BoundSetup<SingleChanPropagator>> {
        let region = bound_region([&self.r_min, &self.r_match, &self.r_max], &self.boundaries)?;
        let inwards = self.propagator_in.as_ref().unwrap_or(&self.propagator).clone();

        Ok(BoundSetup::new(region, self.propagator.clone(), inwards))
    }
}

/// A located single-channel bound state.
///
/// The wave function is null if not asked for.
#[derive(Clone, Debug, Record)]
pub struct SingleChanBoundData {
    pub nodes: u64,
    /// The value of the dependant parameter in atomic units.
    pub parameter: f64,

    #[record(flatten)]
    pub wave_function: Option<WaveFunction<f64>>,
}

/// The bound states of the channel: the values of the dependant parameter (a system or
/// calculation input) at which a bound state lies, located by node count
/// ([`coupled_chan::single_chan::bound`]).
///
/// The dependant is set with the modifiers of the search registry; the region and the
/// propagators are built once from the input before the search, so a dependant changing them has
/// no effect.
pub struct SingleChanBoundStatesCalc<I> {
    registry: ModifierRegistry<I, SingleChanBoundInput>,
}

impl<I> SingleChanBoundStatesCalc<I> {
    /// Creates the calculation with the dependant parameters of `registry`.
    pub fn new(registry: ModifierRegistry<I, SingleChanBoundInput>) -> Self {
        Self { registry }
    }
}

impl<I> SingleCalc<I> for SingleChanBoundStatesCalc<I> {
    type Input = SingleChanBoundInput;
    type Data = SingleChanBoundData;

    /// Returns the schema of the input, in which `dependant` has the parameters of the modifiers.
    fn input_schema(&self, generator: &mut SchemaGenerator) -> Schema {
        let mut schema = SingleChanBoundInput::json_schema(generator);
        name_searched_parameters(&mut schema, &self.registry, generator);

        schema
    }

    fn validate_input(&self, input: &SingleChanBoundInput) -> Result<()> {
        input.setup()?;
        input.wave_function.saved_tolerance()?;
        DependantSearch::new(&self.registry, &input.dependant, &input.search)?;

        Ok(())
    }

    /// Locates the bound states lazily, one per item. If the input is invalid or the system does
    /// not have one channel, the only item is the error.
    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut SingleChanBoundInput,
    ) -> impl IntoIterator<Item = Result<SingleChanBoundData>> {
        let prepared = input.setup().and_then(|setup| {
            collision_w_function(system, 0.0)?;
            let dependant = DependantSearch::new(&self.registry, &input.dependant, &input.search)?;
            let wave_tolerance = input.wave_function.saved_tolerance()?;
            let evaluator = Evaluator {
                system,
                input,
                modifier: dependant.modifier,
                setup,
                wave_tolerance,
            };

            Ok((dependant.search, evaluator))
        });

        locate_states(
            prepared,
            |evaluator, p| {
                let w_function = (evaluator.w_function(p))
                    .expect("the dependant accepts the searched values and the system has one channel, checked before");
                evaluator.setup.mismatch(&w_function)
            },
            |evaluator, state| {
                let wave_function = if let Some(tolerance) = evaluator.wave_tolerance {
                    let w_function = evaluator.w_function(state.parameter)?;
                    let wave = evaluator.setup.wave_function(&w_function);
                    Some(wave.reduced(tolerance).normalized())
                } else {
                    None
                };

                Ok(SingleChanBoundData {
                    nodes: state.nodes,
                    parameter: state.parameter,
                    wave_function,
                })
            },
        )
    }
}

/// The context of [`SingleChanBoundStatesCalc::calculate`]: sets the dependant and builds `W` for
/// it.
struct Evaluator<'s, 'i, I> {
    system: &'s mut System<I>,
    input: &'i mut SingleChanBoundInput,
    modifier: Box<dyn Modify<I, SingleChanBoundInput>>,
    setup: BoundSetup<SingleChanPropagator>,
    /// The tolerance of the saved wave functions, `None` if they are not saved.
    wave_tolerance: Option<f64>,
}

impl<I> Evaluator<'_, '_, I> {
    /// Returns `W` with the dependant set to `parameter`.
    fn w_function(&mut self, parameter: f64) -> Result<CollisionWFunction<ChannelPotential>> {
        set_parameter(&mut *self.modifier, parameter)?;
        self.modifier.apply(&mut self.system.inputs_mut(), self.input);

        let energy = atomic_units::units_converter().scalar_value(&self.input.energy);
        collision_w_function(self.system, energy)
    }
}

/// Grid modifiers of the single-channel bound-state input: `energy`, `r_min`, `r_match`, `r_max`
/// and `step_scaling` (scales the steps of both propagators).
pub fn single_chan_bound_states_mods<I: 'static>() -> ModifierRegistry<I, SingleChanBoundInput> {
    single_chan_bound_states_search_mods()
        .with(
            "r_min",
            ModifierRecipe::set_calc(|c: &mut SingleChanBoundInput, r: &Scalar<Length>| c.r_min = r.clone()),
        )
        .with(
            "r_match",
            ModifierRecipe::set_calc(|c: &mut SingleChanBoundInput, r: &Scalar<Length>| c.r_match = r.clone()),
        )
        .with(
            "r_max",
            ModifierRecipe::set_calc(|c: &mut SingleChanBoundInput, r: &Scalar<Length>| c.r_max = r.clone()),
        )
        .with(
            "step_scaling",
            ModifierRecipe::set_calc(|c: &mut SingleChanBoundInput, s: &f64| {
                c.propagator.scale_step(*s);
                if let Some(propagator) = &mut c.propagator_in {
                    propagator.scale_step(*s);
                }
            }),
        )
}

/// Dependant modifiers of the single-channel bound-state input that are not system inputs:
/// `energy`.
pub fn single_chan_bound_states_search_mods<I: 'static>() -> ModifierRegistry<I, SingleChanBoundInput> {
    ModifierRegistry::new().with(
        "energy",
        ModifierRecipe::set_calc(|c: &mut SingleChanBoundInput, e: &Scalar<Energy>| c.energy = e.clone()),
    )
}

#[cfg(test)]
mod tests {
    use cc_dataset::arrow_array::Array;
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::types::{
        Float64Type,
        UInt64Type,
    };
    use std::f64::consts::PI;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use cc_math_utils::assert_approx_eq;
    use serde_json::json;

    use super::*;
    use crate::record::test_utils::{
        complex,
        list,
        record_batch,
        tensor,
    };
    use crate::toy::{
        Params,
        ParamsInputs,
        Toy,
        toy,
    };

    const R_MIN: f64 = 1.0;
    const LENGTH: f64 = 2.0;
    const DR: f64 = 1e-3;

    /// The toy system with the one state `|l = 0, m = 0⟩`: the potential is the constant `depth`.
    fn single_toy() -> Toy {
        let params = Params {
            l_max: 0,
            m_max: 0,
            ..Params::default()
        };

        toy(params, Arc::new(AtomicUsize::new(0)))
    }

    /// The toy system with the two channels `l = 0, 1`.
    fn two_channel_toy() -> Toy {
        let params = Params {
            l_max: 1,
            m_max: 0,
            ..Params::default()
        };

        toy(params, Arc::new(AtomicUsize::new(0)))
    }

    fn johnson() -> serde_json::Value {
        json!({ "type": "johnson_log_deriv", "step": { "type": "fixed", "dr": [DR, "bohr"] } })
    }

    #[test]
    fn test_potential_values() {
        let mut toy = single_toy();
        let mut input: PotentialInput = serde_json::from_value(json!({ "distance": [3.0, "bohr"] })).unwrap();

        let values: Vec<EnergyLevelsData> = (PotentialValuesCalc.calculate(&mut toy.system, &mut input).into_iter())
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(values.len(), 1);
        assert_approx_eq!(iter => values[0].energies, [Params::default().depth], 1e-15);
    }

    /// A hard sphere of radius `R_MIN` (`ψ(R_MIN) = 0`) in the constant potential `depth` has the
    /// phase shift `δ = -k R_MIN` with `k = sqrt(2μ (E - depth))`, so `S = e^(-2ik R_MIN)` and the
    /// scattering length `tan(k R_MIN) / k`.
    ///
    /// The Johnson steps of `dr = 1e-3` in the constant `W` give an `S` error of `2.3e-13` and a
    /// relative scattering-length error of `3.8e-13`.
    #[test]
    fn test_hard_sphere_scattering() {
        let mut toy = single_toy();
        let params = Params::default();
        let energy = 0.01;
        let mut input: SingleChanScatteringInput = serde_json::from_value(json!({
            "energy": [energy, "au"],
            "r_min": [R_MIN, "bohr"],
            "r_max": [20.0, "bohr"],
            "boundary": { "type": "set", "value": [0.0, "bohr^(-1/2)"], "derivative": [1.0, "bohr^(-3/2)"] },
            "propagator": johnson(),
        }))
        .unwrap();

        let data: Vec<SValueData> = (SingleChanScatteringCalc.calculate(&mut toy.system, &mut input).into_iter())
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(data.len(), 1);

        let momentum = (2.0 * params.red_mass * (energy - params.depth)).sqrt();
        let expected = Complex64::from_polar(1.0, -2.0 * momentum * R_MIN);
        assert_approx_eq!(data[0].momentum, momentum, 1e-14);
        // |S| = 1, so the absolute difference is also the relative one
        assert_approx_eq!((data[0].s_value - expected).norm(), 0.0, 1e-12);
        assert_approx_eq!(data[0].s_length, (momentum * R_MIN).tan() / momentum, 1e-12);
    }

    /// The input of a search over `dependant` from `min` to `max` in the box `[R_MIN, R_MIN +
    /// LENGTH]` with `ψ' = 0` at both ends.
    fn box_input(dependant: &str, [min, max, err]: [serde_json::Value; 3], energy: f64) -> SingleChanBoundInput {
        let free = json!({ "type": "set", "value": [1.0, "bohr^(-1/2)"], "derivative": [0.0, "bohr^(-3/2)"] });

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
            "propagator": johnson(),
            "get_wave_function": true,
        }))
        .unwrap()
    }

    fn calc() -> SingleChanBoundStatesCalc<ParamsInputs> {
        let registry =
            single_chan_bound_states_search_mods().with("depth", ModifierRecipe::set_input(|i: &ParamsInputs| i.depth));

        SingleChanBoundStatesCalc::new(registry)
    }

    /// The `n`-th state of the box, `depth + (n π / L)² / 2μ`.
    fn box_energy(n: u64, depth: f64) -> f64 {
        depth + (n as f64 * PI / LENGTH).powi(2) / (2.0 * Params::default().red_mass)
    }

    /// The states of the box over the energy are [`box_energy`] with `n` nodes.
    ///
    /// The Johnson steps of `dr = 1e-3` in the constant `W` give energy errors up to `4.2e-14`
    /// absolute, `1.8e-14` relative.
    #[test]
    fn test_box_states_over_energy() {
        let mut toy = single_toy();
        let depth = Params::default().depth;

        let mut input = box_input("energy", [json!([-3.5, "au"]), json!([2.0, "au"]), json!([1e-12, "au"])], 0.0);
        let states: Vec<SingleChanBoundData> = (calc().calculate(&mut toy.system, &mut input).into_iter())
            .collect::<Result<_>>()
            .unwrap();

        assert_eq!(states.len(), 3);
        for (n, state) in states.iter().enumerate() {
            assert_eq!(state.nodes, n as u64);
            assert_approx_eq!(state.parameter, box_energy(n as u64, depth), 1e-12, "n = {n}");

            // `cos(n pi (r - r_min) / L)` needs far fewer distances than the 1e-3 steps
            let wave = state.wave_function.as_ref().unwrap();
            assert!(wave.distances.len() < 100, "n = {n}, {} distances", wave.distances.len());
            assert_approx_eq!(wave.squared_norm(), 1.0, 1e-13, "n = {n}");
        }
    }

    /// A search over a system input: at the energy of the `n = 1` state for `depth = -3`, the
    /// search over the depth finds `-3` again.
    #[test]
    fn test_box_states_over_depth() {
        let mut toy = single_toy();
        let depth = Params::default().depth;

        let mut input = box_input("depth", [json!(-3.5), json!(-2.5), json!(1e-12)], box_energy(1, depth));
        let states: Vec<SingleChanBoundData> = (calc().calculate(&mut toy.system, &mut input).into_iter())
            .collect::<Result<_>>()
            .unwrap();

        assert_eq!(states.len(), 1);
        // the depth error is `5e-14`
        assert_eq!(states[0].nodes, 1);
        assert_approx_eq!(states[0].parameter, depth, 1e-12);
    }

    /// The calculations on a system with two channels yield only an error.
    #[test]
    fn test_two_channels() {
        let mut toy = two_channel_toy();

        let error = collision_w_function(&mut toy.system, 0.0).err().unwrap();
        assert!(error.to_string().contains("not 2"), "{error}");

        let mut input = PotentialInput::default();
        let results: Vec<_> = PotentialValuesCalc
            .calculate(&mut toy.system, &mut input)
            .into_iter()
            .collect();
        assert!(matches!(results[..], [Err(_)]));

        let mut input = box_input("energy", [json!([-3.5, "au"]), json!([2.0, "au"]), json!([1e-12, "au"])], 0.0);
        let results: Vec<_> = calc().calculate(&mut toy.system, &mut input).into_iter().collect();
        assert!(matches!(results[..], [Err(_)]));
    }

    #[test]
    fn test_record() {
        let mut data = SingleChanBoundData {
            nodes: 3,
            parameter: -0.5,
            wave_function: Some(WaveFunction {
                distances: vec![1.0, 2.0, 4.0],
                values: vec![0.1, 0.2, 0.3],
            }),
        };
        let row = record_batch(&data);
        assert_eq!(row["nodes"].as_primitive::<UInt64Type>().value(0), 3);
        assert_eq!(row["parameter"].as_primitive::<Float64Type>().value(0), -0.5);
        assert_eq!(list(&row, "distances"), [1.0, 2.0, 4.0]);
        assert_eq!(tensor(&row, "wave_function"), (vec![0.1, 0.2, 0.3], vec![3, 1]));

        data.wave_function = None;
        let row = record_batch(&data);
        assert!(row["distances"].is_null(0) && row["wave_function"].is_null(0));
    }

    #[test]
    fn test_scattering_record() {
        let row = record_batch(&SValueData {
            s_value: Complex64::new(0.6, 0.8),
            momentum: 1.0,
            s_length: 2.0,
            cross_section: 3.0,
        });

        assert_eq!(complex(&row["s_value"]), [[0.6, 0.8]]);
        let values = ["momentum", "s_length", "cross_section"].map(|name| row[name].as_primitive::<Float64Type>().value(0));
        assert_eq!(values, [1.0, 2.0, 3.0]);
    }
}
