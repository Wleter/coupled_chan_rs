use std::cell::RefCell;
use std::rc::Rc;

use anyhow::{
    Context,
    Result,
    ensure,
};
use cc_system::{
    Coupling,
    System,
};
use coupled_chan::bound::{
    BoundRegion,
    BoundSearch,
    BoundSetup,
    BoundState,
    Mismatch,
    NodeRange,
    SearchMethod,
    StateOrder,
    WaveFunction,
};
use coupled_chan::coupling::CollisionWMatrix;
use schemars::{
    JsonSchema,
    Schema,
    SchemaGenerator,
};
use serde::Deserialize;
use serde_json::Number;
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
};

use crate::calculations::collision_w_matrix;
use crate::calculations::entrance::Entrance;
use crate::calculations::scattering::{
    Boundary,
    CoupledChanPropagator,
};
use crate::dependence::SingleCalc;
use crate::grid::NamedValue;
use crate::modifier::{
    GridModifier,
    ModifierLookup,
    ModifierRecipe,
    ModifierRegistry,
    Modify,
};
use crate::parameter_schema::name_searched_parameters;
use crate::record::Record;

/// The range of the parameter in which bound states are searched for. All fields have to name the
/// same parameter.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RegionParams {
    /// The lower limit of the range, e.g. `{ "energy": [-2, "GHz"] }`.
    pub min: NamedValue,
    /// The upper limit of the range.
    pub max: NamedValue,
    /// The accuracy to which the parameter is found.
    pub err: NamedValue,
}

impl RegionParams {
    pub fn is_compatible(&self) -> bool {
        self.min.name == self.max.name && self.max.name == self.err.name
    }
}

/// The input of a bound-state calculation.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct BoundStateCalcInput {
    /// The channel whose threshold is the zero of `energy`.
    #[serde(default)]
    #[schemars(extend("default" = 0))]
    pub entrance: Entrance,
    /// The energy relative to the threshold of the entrance channel, negative below it. A search
    /// over the energy replaces it.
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
    pub propagator: CoupledChanPropagator,
    /// The propagator inwards.
    #[serde(default)]
    pub propagator_in: Option<CoupledChanPropagator>,

    /// Whether to save the part of each channel in the norm of the states.
    #[serde(default)]
    pub get_occupations: bool,
    #[serde(flatten)]
    pub wave_function: WaveFunctionSettings,

    #[serde(flatten)]
    pub search: BoundSearchSettings,
}

impl BoundStateCalcInput {
    /// Returns the matching setup: the region in atomic units, `propagator` outwards and
    /// `propagator_in` (or `propagator`) inwards.
    ///
    /// # Errors
    ///
    /// Returns an error if the radii are not finite and increasing.
    pub fn setup(&self) -> anyhow::Result<BoundSetup<CoupledChanPropagator>> {
        let region = bound_region([&self.r_min, &self.r_match, &self.r_max], &self.boundaries)?;
        let inwards = self.propagator_in.as_ref().unwrap_or(&self.propagator).clone();

        Ok(BoundSetup::new(region, self.propagator.clone(), inwards))
    }
}

/// The input settings of the saved wave functions of bound states.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
pub struct WaveFunctionSettings {
    /// Whether to save the wave functions of the states.
    #[serde(default)]
    pub get_wave_function: bool,
    /// The accuracy of the saved wave functions, relative to their largest value. Only the
    /// distances needed by a spline of degree 5 to reproduce the calculated values to within it are
    /// saved; all of them for 0.
    #[serde(default = "default_wave_function_tolerance")]
    #[schemars(range(min = 0))]
    pub wave_function_tolerance: f64,
}

fn default_wave_function_tolerance() -> f64 {
    1e-6
}

impl WaveFunctionSettings {
    /// Returns the tolerance of the saved wave functions (see [`WaveFunction::reduced`]), or `None`
    /// if they are not saved.
    ///
    /// # Errors
    ///
    /// Returns an error if `wave_function_tolerance` is negative or not finite.
    pub fn saved_tolerance(&self) -> anyhow::Result<Option<f64>> {
        let tolerance = self.wave_function_tolerance;
        ensure!(
            tolerance.is_finite() && tolerance >= 0.,
            "wave_function_tolerance has to be positive or 0, got {tolerance}"
        );

        Ok(self.get_wave_function.then_some(tolerance))
    }
}

/// Returns the bound-state region with the radii `r_min`, `r_match`, `r_max` in atomic units and
/// the inner and outer `boundaries`.
///
/// # Errors
///
/// Returns an error if the radii are not finite and increasing.
pub fn bound_region(radii: [&Scalar<Length>; 3], boundaries: &(Boundary, Boundary)) -> anyhow::Result<BoundRegion> {
    let converter = atomic_units::units_converter();
    let [r_min, r_match, r_max] = radii.map(|r| converter.scalar_value(r));

    Ok(BoundRegion::new(r_min, r_match, r_max)?.with_boundaries(boundaries.0.condition(), boundaries.1.condition()))
}

/// The input settings of a bound-state search, see [`BoundSearch`].
#[derive(Clone, Debug, Default, Deserialize, schemars::JsonSchema)]
pub struct BoundSearchSettings {
    /// The order in which the states are searched for.
    #[serde(default)]
    pub node_monotony: NodeMonotony,
    /// The states to search for by their number of nodes, by default all in the range of
    /// `dependant`.
    #[serde(default)]
    pub node_range: Option<NodeRangeTarget>,
    /// How a state is located, by default with `Brent` in at most 30 iterations.
    #[serde(default)]
    pub search_method: BoundSearchMethod,
}

impl BoundSearchSettings {
    /// Returns the search for the states between the parameters `range` with these settings.
    ///
    /// # Errors
    ///
    /// Returns an error if `range` is not finite or `tolerance` is not finite and positive.
    pub fn search(&self, range: [f64; 2], tolerance: f64) -> anyhow::Result<BoundSearch> {
        let mut search = BoundSearch::new(range, tolerance)?
            .with_method(self.search_method.into())
            .with_order(self.node_monotony.into());
        if let Some(node_range) = self.node_range {
            search = search.with_node_range(node_range.into());
        }

        Ok(search)
    }
}

/// The order of the located states, see [`StateOrder`].
#[derive(Debug, Default, Clone, Copy, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub enum NodeMonotony {
    /// From the most nodes to the fewest.
    Decreasing,
    /// From the fewest nodes to the most.
    #[default]
    Increasing,
}

impl From<NodeMonotony> for StateOrder {
    fn from(value: NodeMonotony) -> Self {
        match value {
            NodeMonotony::Decreasing => StateOrder::Descending,
            NodeMonotony::Increasing => StateOrder::Ascending,
        }
    }
}

/// The search method, see [`SearchMethod`].
#[derive(Debug, Clone, Copy, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub enum BoundSearchMethod {
    /// Bisection by the number of nodes, then Brent's method with at most the given number of
    /// iterations. Needs fewer propagations than `Bisection`.
    Brent(u32),
    /// Bisection by the number of nodes alone.
    Bisection,
}

impl Default for BoundSearchMethod {
    fn default() -> Self {
        Self::Brent(30)
    }
}

impl From<BoundSearchMethod> for SearchMethod {
    fn from(value: BoundSearchMethod) -> Self {
        match value {
            BoundSearchMethod::Brent(max_iter) => SearchMethod::Brent { max_iter },
            BoundSearchMethod::Bisection => SearchMethod::Bisection,
        }
    }
}

/// The node counts searched for, see [`NodeRange`].
#[derive(Clone, Debug, Copy, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub enum NodeRangeTarget {
    /// The states with numbers of nodes from the first to the second one, inclusive.
    Range(u64, u64),
    /// The given number of states with the fewest nodes.
    BottomRange(u64),
    /// The given number of states with the most nodes.
    TopRange(u64),
}

impl From<NodeRangeTarget> for NodeRange {
    fn from(value: NodeRangeTarget) -> Self {
        match value {
            NodeRangeTarget::Range(min, max) => NodeRange::Between(min, max),
            NodeRangeTarget::BottomRange(count) => NodeRange::Lowest(count),
            NodeRangeTarget::TopRange(count) => NodeRange::Highest(count),
        }
    }
}

/// A located bound state.
///
/// Outputs not asked for are null.
#[derive(Clone, Debug, Record)]
pub struct BoundStateData {
    pub nodes: u64,
    /// The value of the dependant parameter in atomic units.
    pub parameter: f64,

    pub occupations: Option<Vec<f64>>,
    #[record(flatten)]
    pub wave_function: Option<WaveFunction<Vec<f64>>>,
}

/// The outputs of a located state that a bound-state input asks for besides its parameter.
#[derive(Clone, Copy, Debug)]
pub struct StateOutputs {
    pub occupations: bool,
    /// The tolerance of the saved wave function (see [`WaveFunction::reduced`]), `None` if it is
    /// not asked for.
    pub wave_function: Option<f64>,
}

impl StateOutputs {
    /// Returns the outputs `input` asks for.
    ///
    /// # Errors
    ///
    /// Returns an error if the tolerance of the wave functions is invalid.
    pub fn of(input: &BoundStateCalcInput) -> anyhow::Result<Self> {
        Ok(Self {
            occupations: input.get_occupations,
            wave_function: input.wave_function.saved_tolerance()?,
        })
    }

    /// Returns the data of `state`, calling `wave_function` for its wave function (see
    /// [`BoundSetup::wave_function`]) only if an output needs it; `None` from it (no matching
    /// eigenvalue for the state) is an error. The occupations are of the wave function at all
    /// radii; the saved one is normalised after it is reduced.
    pub fn data(
        self,
        state: BoundState,
        wave_function: impl FnOnce() -> anyhow::Result<Option<WaveFunction<Vec<f64>>>>,
    ) -> anyhow::Result<BoundStateData> {
        let mut occupations = None;
        let mut wave = None;

        if self.occupations || self.wave_function.is_some() {
            let function = wave_function()?.ok_or_else(|| {
                anyhow::anyhow!(
                    "no matching eigenvalue for the state with {} nodes at {}",
                    state.nodes,
                    state.parameter
                )
            })?;

            if self.occupations {
                occupations = Some(function.occupations())
            }
            if let Some(tolerance) = self.wave_function {
                wave = Some(function.reduced(tolerance).normalized())
            }
        }

        Ok(BoundStateData {
            nodes: state.nodes,
            parameter: state.parameter,

            occupations,
            wave_function: wave,
        })
    }
}

/// Returns the iterator locating the states of a search, with `mismatch(context, p)` the matching
/// result at the parameter `p` and `data(context, state)` the output for a located state.
///
/// Both closures share `context` (typically the system and the calculation input, which they set
/// to the parameter), one at a time. If `prepared` is an error, it is the only item.
pub fn locate_states<S, M, D>(
    prepared: anyhow::Result<(BoundSearch, S)>,
    mut mismatch: impl FnMut(&mut S, f64) -> M,
    mut data: impl FnMut(&mut S, BoundState) -> anyhow::Result<D>,
) -> impl Iterator<Item = anyhow::Result<D>>
where
    M: Mismatch,
{
    let (error, states) = match prepared {
        Ok((search, context)) => {
            let context = Rc::new(RefCell::new(context));
            let states = {
                let context = Rc::clone(&context);
                search.find(move |p| mismatch(&mut context.borrow_mut(), p))
            };

            (None, Some(states.map(move |state| data(&mut context.borrow_mut(), state?))))
        }
        Err(error) => (Some(error), None),
    };

    error.map(Err).into_iter().chain(states.into_iter().flatten())
}

/// The bound states: the values of the dependant parameter (a system or calculation input) at
/// which a bound state lies, located by node count ([`coupled_chan::bound`]).
///
/// The dependant is set with the modifiers of the search registry; the region and the
/// propagators are built once from the input before the search, so a dependant changing them has
/// no effect.
pub struct BoundStatesCalc<I> {
    pub(crate) registry: ModifierRegistry<I, BoundStateCalcInput>,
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

    /// Returns the schema of the input, in which `dependant` has the parameters of the modifiers.
    fn input_schema(&self, generator: &mut SchemaGenerator) -> Schema {
        let mut schema = BoundStateCalcInput::json_schema(generator);
        name_searched_parameters(&mut schema, &self.registry, generator);

        schema
    }

    fn validate_input(&self, input: &BoundStateCalcInput) -> Result<()> {
        input.setup()?;
        StateOutputs::of(input)?;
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
        let prepared = input.setup().and_then(|setup| {
            let dependant = DependantSearch::new(&self.registry, &input.dependant, &input.search)?;
            // the dependant does not change the basis, so the channel exists at all of its values
            input.entrance.index(&system.asymptotic_states())?;
            let outputs = StateOutputs::of(input)?;
            let evaluator = Evaluator {
                system,
                input,
                modifier: dependant.modifier,
                setup,
                outputs,
            };

            Ok((dependant.search, evaluator))
        });

        locate_states(
            prepared,
            |evaluator, p| {
                let w_matrix =
                    (evaluator.w_matrix(p)).expect("the dependant and the entrance channel are checked before the search");
                evaluator.setup.mismatch(&w_matrix)
            },
            |evaluator, state| {
                evaluator.outputs.data(state, || {
                    let w_matrix = evaluator.w_matrix(state.parameter)?;
                    Ok(evaluator.setup.wave_function(&w_matrix, state.nodes))
                })
            },
        )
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
    outputs: StateOutputs,
}

impl<I> Evaluator<'_, '_, I> {
    /// Returns `W` with the dependant set to `parameter`.
    fn w_matrix(&mut self, parameter: f64) -> Result<CollisionWMatrix<Coupling>> {
        set_parameter(&mut *self.modifier, parameter)?;
        self.modifier.apply(&mut self.system.inputs_mut(), self.input);

        let energy = atomic_units::units_converter().scalar_value(&self.input.energy);
        collision_w_matrix(self.system, energy, &self.input.entrance)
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
    use hilbert_space::faer::Side;
    use serde_json::json;

    use super::*;
    use crate::dependence::DependenceCalc;
    use crate::problem::schema_validate;
    use crate::record::SPLINE_DEGREE_KEY;
    use crate::record::test_utils::{
        list,
        record_batch,
        tensor,
    };
    use crate::toy::{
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

    /// The saved wave function is reduced and normalised, the occupations are of the full one: for
    /// `(sin(r), 2 sin(r))` from 0 to `pi` they are `pi / 2` and `2 pi`.
    #[test]
    fn test_state_outputs() {
        let distances: Vec<f64> = (0..=1000).map(|i| PI * i as f64 / 1000.0).collect();
        let values = distances.iter().map(|r| vec![r.sin(), 2.0 * r.sin()]).collect();
        let wave = WaveFunction { distances, values };
        let state = BoundState {
            nodes: 0,
            parameter: -0.5,
        };
        let data = |occupations, wave_function| {
            let outputs = StateOutputs {
                occupations,
                wave_function,
            };
            outputs.data(state, || Ok(Some(wave.clone()))).unwrap()
        };

        let reduced = data(true, Some(1e-6));
        assert_approx_eq!(iter => reduced.occupations.unwrap(), [PI / 2.0, 2.0 * PI], 1e-13);
        let reduced = reduced.wave_function.unwrap();
        assert!(reduced.distances.len() < 50, "{} distances", reduced.distances.len());
        assert_approx_eq!(iter => reduced.occupations(), [0.2, 0.8], 1e-13);

        let full = data(false, Some(0.0));
        assert!(full.occupations.is_none());
        assert_eq!(full.wave_function.unwrap().distances, wave.distances);

        assert!(data(true, None).wave_function.is_none());
    }

    /// `wave_function_tolerance` is `1e-6` by default and has to be positive or 0.
    #[test]
    fn test_wave_function_tolerance() {
        let tolerance = |settings| {
            let settings: WaveFunctionSettings = serde_json::from_value(settings).unwrap();
            settings.saved_tolerance()
        };

        assert_eq!(tolerance(json!({})).unwrap(), None);
        assert_eq!(tolerance(json!({ "get_wave_function": true })).unwrap(), Some(1e-6));
        let zero = json!({ "get_wave_function": true, "wave_function_tolerance": 0 });
        assert_eq!(tolerance(zero).unwrap(), Some(0.0));

        let error = tolerance(json!({ "wave_function_tolerance": -1e-6 })).unwrap_err();
        assert!(error.to_string().contains("positive or 0"), "{error}");

        let mut input = box_input("depth", [json!(-3.5), json!(-2.5), json!(1e-6)], 0.0);
        input.wave_function.wave_function_tolerance = -1e-6;
        assert!(calc().validate_input(&input).is_err());
        let mut toy = box_toy();
        let results: Vec<_> = (calc().calculate(&mut toy.system, &mut input).into_iter()).collect();
        assert!(matches!(results[..], [Err(_)]));
    }

    #[test]
    fn test_record() {
        let mut data = BoundStateData {
            nodes: 3,
            parameter: -0.5,
            occupations: Some(vec![0.25, 0.75]),
            wave_function: Some(WaveFunction {
                distances: vec![1.0, 2.0, 4.0],
                values: vec![vec![0.1, 0.2], vec![0.3, 0.4], vec![0.5, 0.6]],
            }),
        };
        let row = record_batch(&data);
        assert_eq!(row["nodes"].as_primitive::<UInt64Type>().value(0), 3);
        assert_eq!(row["parameter"].as_primitive::<Float64Type>().value(0), -0.5);
        assert_eq!(list(&row, "distances"), [1.0, 2.0, 4.0]);
        assert_eq!(
            tensor(&row, "wave_function"),
            (vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6], vec![3, 2])
        );
        assert_eq!(list(&row, "occupations"), [0.25, 0.75]);
        let schema = row.schema();
        let wave_function = schema.field_with_name("wave_function").unwrap();
        assert_eq!(wave_function.metadata()[SPLINE_DEGREE_KEY], "5");

        data.wave_function = None;
        let row = record_batch(&data);
        assert!(row["distances"].is_null(0) && row["wave_function"].is_null(0));
    }

    /// Returns the problems of an input changed by `change`, by the schema of the calculation with
    /// the grid parameters of `bound_states_mods` and the search parameters `energy` and `depth`.
    fn schema_problems(change: serde_json::Value) -> String {
        let search = bound_states_search_mods().with("depth", ModifierRecipe::set_input(|i: &ParamsInputs| i.depth));
        let calc = DependenceCalc::new(BoundStatesCalc::new(search), bound_states_mods());
        let mut generator = SchemaGenerator::default();
        let mut schema = calc.input_schema_with_grid(&mut generator);
        schema.insert("$defs".into(), generator.take_definitions(true).into());

        let mut input = json!({
            "save_filepath": "bounds",
            "dependant": { "min": { "energy": [-1, "GHz"] }, "max": { "energy": [0, "GHz"] }, "err": { "energy": [1, "Hz"] } },
            "r_min": [1, "bohr"],
            "r_match": [2, "bohr"],
            "r_max": [3, "bohr"],
            "propagator": { "type": "johnson_log_deriv", "step": { "type": "fixed", "dr": [1, "bohr"] } },
        });
        for (key, value) in change.as_object().unwrap() {
            input[key] = value.clone();
        }

        schema_validate(schema.as_value(), &input).map_or_else(|x| x.to_string(), |_| String::new())
    }

    #[test]
    fn test_schema_names_parameters() {
        let linear =
            |start: serde_json::Value| json!({ "grid": { "type": "linear", "start": start, "end": start, "n": 2 } });
        let points = |name: &str, value: serde_json::Value| {
            let points = json!({ "type": "points", "name": name, "values": [value] });
            json!({ "grid": { "type": "sum", "components": [points] } })
        };
        let search = |x: serde_json::Value| json!({ "dependant": { "min": x, "max": x, "err": x } });

        for valid in [
            json!({}),
            linear(json!({ "r_max": [5, "bohr"] })),
            points("r_max", json!([5, "bohr"])),
            points("step_scaling", json!(0.5)),
            search(json!({ "depth": 1.0 })),
        ] {
            assert_eq!(schema_problems(valid.clone()), "", "{valid}");
        }

        // `depth` can be searched, but is not in the modifiers of the grid
        for (invalid, path, message) in [
            (linear(json!({ "depth": 1.0 })), "`grid.start`", "\"r_max\", \"r_min\""),
            (linear(json!({ "r_max": [5, "GHz"] })), "`grid.start.r_max.1`", "\"bohr\""),
            (
                points("depth", json!(1.0)),
                "`grid.components.0.name`",
                "\"r_max\", \"r_min\"",
            ),
            (
                points("r_max", json!([5, "GHz"])),
                "`grid.components.0.values.0.1`",
                "\"bohr\"",
            ),
            (
                search(json!({ "r_max": [5, "bohr"] })),
                "`dependant.min`",
                "\"depth\", \"energy\"",
            ),
        ] {
            let problems = schema_problems(invalid);
            assert!(problems.contains(path) && problems.contains(message), "{problems}");
        }

        // the limits are checked by the schema of the grid and by that of its parameters
        let problems =
            schema_problems(json!({ "grid": { "type": "linear", "start": 5, "end": { "r_max": [5, "bohr"] }, "n": 2 } }));
        assert_eq!(problems.matches("`grid.start`").count(), 1, "{problems}");
    }
}
